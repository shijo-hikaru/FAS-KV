"""Offline calibration of the shared future-attention directions (paper Sec. 4 and the appendix).

For every calibration document ``m`` we split the token sequence into a cached
context ``[0, T_m)`` and a pseudo-future ``[T_m, T_m + H_m)`` with
``H_m = min(128, L_m - T_min)``, ``T_min = 128``.  For every layer ``l`` and KV head ``h``:

1. Oracle target.  The future queries of all query heads sharing
   the KV head attend causally over the full sequence; their attention to each
   cached non-sink token ``i in I_m = [K_sink, T_m)`` is averaged into ``alpha_i``
   and turned into the centred log target ``y_i = log(alpha_i + delta) - mean``.
2. Oracle direction.  Ridge regression of ``y`` on the centred post-RoPE
   keys, ``lambda_m = 0.1 * median(positive eigenvalues of X^T X)``, then unit
   normalisation.
3. Boundary canonicalisation:  ``u_m = R(-T_m) w^_m``.
4. Shared direction:  ``mu = normalize(mean_m u_m)``.
5. Scale:  ``z_m = X_m R(T_m) mu``,
   ``beta_m = z^T y / (z^T z + lambda_beta)``, ``beta = mean_m beta_m``.

Steps 1-3 run in a first pass over the data, step 5 in a second pass, so that only
``O(d)`` numbers per (sample, layer, head) are kept in memory.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass

import torch
from kvpress.utils import get_prerope_key_states, get_prerope_query_states
from torch import nn

from fas_kv.directions import FASKVDirections
from fas_kv.rope import inv_freq_by_layer, language_model, rotate

logger = logging.getLogger(__name__)

# Calibration corpora: (name, dataset, config, split, text field).
CALIBRATION_SOURCES = (
    ("en_wikipedia", "wikimedia/wikipedia", "20231101.en", "train", "text"),
    ("en_c4", "allenai/c4", "en", "train", "text"),
    ("en_cnn_dailymail", "abisee/cnn_dailymail", "3.0.0", "train", "article"),
)


@dataclass
class CalibrationConfig:
    max_length: int = 4224  # cached context (4096) + pseudo-future (128)
    future_tokens: int = 128  # H
    min_context: int = 128  # T_min
    n_sink: int = 4  # K_sink, excluded from the fit
    delta: float = 1e-6  # log(alpha + delta)
    ridge_rel: float = 0.1  # lambda_m = ridge_rel * median eigenvalue
    beta_ridge: float = 1e-2  # lambda_beta


# --------------------------------------------------------------------------- data
def load_calibration_texts(n_per_source: int = 64, min_chars: int = 200) -> dict[str, list[str]]:
    """First ``n_per_source`` documents with at least ``min_chars`` characters from each corpus (streaming)."""
    from datasets import load_dataset

    texts: dict[str, list[str]] = {}
    for name, dataset, config, split, field_name in CALIBRATION_SOURCES:
        stream = load_dataset(dataset, config, split=split, streaming=True)
        texts[name] = []
        for row in stream:
            text = str(row.get(field_name) or "").strip()
            if len(text) >= min_chars:
                texts[name].append(text)
                if len(texts[name]) >= n_per_source:
                    break
        logger.info("Loaded %d calibration documents from %s", len(texts[name]), name)
    return texts


def split_context_future(length: int, config: CalibrationConfig) -> tuple[int, int] | None:
    """Return ``(T_m, H_m)`` for a document of ``length`` tokens, or None if it is too short.

    ``H_m = min(128, L_m - T_min)``.  For documents shorter than ``2 * T_min``
    the minimum context shrinks to half of the document, so that every calibration
    document contributes a context and a pseudo-future of comparable length.
    """
    min_context = max(config.n_sink + 2, min(config.min_context, length // 2))
    horizon = min(config.future_tokens, length - min_context)
    if horizon < 1:
        return None
    return length - horizon, horizon


# ------------------------------------------------------------------ model capture
@dataclass
class _LayerCapture:
    keys: torch.Tensor  # (kv_heads, L, d) post-RoPE, float32
    future_queries: torch.Tensor  # (q_heads, H, d) post-RoPE, float32
    scaling: float


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos.unsqueeze(1) + rotated * sin.unsqueeze(1)


@torch.inference_mode()
def _capture_layers(model: nn.Module, input_ids: torch.Tensor, boundary: int) -> Iterator[tuple[int, _LayerCapture]]:
    """Run one forward pass and yield post-RoPE keys and pseudo-future queries per layer."""
    captured: dict[int, _LayerCapture] = {}

    def hook(module, args, kwargs, output):
        hidden = kwargs.get("hidden_states", args[0] if args else None)
        cos, sin = kwargs["position_embeddings"]
        keys = _apply_rope(get_prerope_key_states(module, hidden), cos, sin)
        queries = get_prerope_query_states(module, hidden[:, boundary:])
        queries = _apply_rope(queries, cos[:, boundary:], sin[:, boundary:])
        scaling = float(getattr(module, "scaling", module.head_dim**-0.5))
        captured[int(module.layer_idx)] = _LayerCapture(keys[0].float(), queries[0].float(), scaling)

    lm = language_model(model)
    handles = [layer.self_attn.register_forward_hook(hook, with_kwargs=True) for layer in lm.layers]
    try:
        lm(input_ids=input_ids.to(next(model.parameters()).device), use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    yield from sorted(captured.items())


def _oracle_target(capture: _LayerCapture, boundary: int, config: CalibrationConfig) -> torch.Tensor:
    """Centred log future attention ``y`` for cached non-sink tokens, shape ``(kv_heads, N_m)``."""
    keys, queries = capture.keys, capture.future_queries
    kv_heads, length, _ = keys.shape
    group = queries.shape[0] // kv_heads
    horizon = queries.shape[1]
    grouped = queries.view(kv_heads, group, horizon, -1)
    logits = torch.einsum("hgqd,hnd->hgqn", grouped, keys) * capture.scaling
    query_pos = torch.arange(boundary, boundary + horizon, device=keys.device)
    key_pos = torch.arange(length, device=keys.device)
    logits = logits.masked_fill(key_pos[None, :] > query_pos[:, None], -torch.inf)
    alpha = logits.softmax(dim=-1).mean(dim=(1, 2))[:, config.n_sink : boundary]  # mean future attention alpha_i
    y = torch.log(alpha + config.delta)
    return y - y.mean(dim=-1, keepdim=True)  # centred log target


def _centered_keys(capture: _LayerCapture, boundary: int, config: CalibrationConfig) -> torch.Tensor:
    x = capture.keys[:, config.n_sink : boundary]
    return x - x.mean(dim=1, keepdim=True)  # centred keys


def _ridge_direction(x: torch.Tensor, y: torch.Tensor, ridge_rel: float) -> torch.Tensor:
    """Unit-norm ridge direction per head; x: (heads, N, d), y: (heads, N)."""
    x, y = x.double().cpu(), y.double().cpu()
    gram = x.transpose(1, 2) @ x
    rhs = torch.einsum("hnd,hn->hd", x, y)
    directions = []
    eye = torch.eye(gram.shape[-1], dtype=gram.dtype)
    for g, r in zip(gram, rhs):
        eig = torch.linalg.eigvalsh(g)
        positive = eig[eig > 1e-8]  # numerically positive eigenvalues
        lam = ridge_rel * (positive.median() if positive.numel() else torch.tensor(1.0, dtype=g.dtype))
        w = torch.linalg.solve(g + lam * eye, r)
        directions.append(w / w.norm().clamp_min(1e-12))
    return torch.stack(directions)


# --------------------------------------------------------------------- calibration
def _encode(tokenizer, texts: Iterable[str], config: CalibrationConfig) -> list[tuple[torch.Tensor, int]]:
    samples = []
    for text in texts:
        ids = tokenizer(text, return_tensors="pt", add_special_tokens=True).input_ids[:, : config.max_length]
        split = split_context_future(ids.shape[1], config)
        if split is None or split[0] <= config.n_sink + 1:
            continue
        samples.append((ids, split[0]))
    return samples


def calibrate(
    model: nn.Module,
    tokenizer,
    texts: Iterable[str] | dict[str, list[str]],
    config: CalibrationConfig | None = None,
    span_layers: tuple[int, ...] | None = None,
    progress: bool = True,
) -> FASKVDirections:
    """Fit the FAS-KV directions of ``model`` on calibration ``texts``."""
    config = config or CalibrationConfig()
    flat = [t for group in texts.values() for t in group] if isinstance(texts, dict) else list(texts)
    samples = _encode(tokenizer, flat, config)
    if not samples:
        raise RuntimeError("No calibration document is long enough.")
    inv_freq = inv_freq_by_layer(model)

    def iterate(desc: str):
        if not progress:
            return samples
        from tqdm.auto import tqdm

        return tqdm(samples, desc=desc)

    # Pass 1: canonical oracle directions u_m -> shared direction mu.
    u_sum: dict[int, torch.Tensor] = {}
    for ids, boundary in iterate("FAS-KV calibration (directions)"):
        for layer_idx, capture in _capture_layers(model, ids, boundary):
            y = _oracle_target(capture, boundary, config)
            w_post = _ridge_direction(_centered_keys(capture, boundary, config), y, config.ridge_rel)
            u = rotate(w_post, -boundary, inv_freq[layer_idx])
            u_sum[layer_idx] = u_sum.get(layer_idx, 0) + u
    layers = sorted(u_sum)
    mu = torch.stack([u_sum[i] / u_sum[i].norm(dim=-1, keepdim=True) for i in layers])  # (L, H, d)

    # Pass 2: per-sample scalar fit beta_m -> beta.
    beta_sum = torch.zeros(mu.shape[:2], dtype=torch.float64)
    for ids, boundary in iterate("FAS-KV calibration (scale)"):
        for layer_idx, capture in _capture_layers(model, ids, boundary):
            y = _oracle_target(capture, boundary, config).double().cpu()
            x = _centered_keys(capture, boundary, config).double().cpu()
            direction = rotate(mu[layer_idx], boundary, inv_freq[layer_idx])  # R(T_m) mu
            z = torch.einsum("hnd,hd->hn", x, direction)
            beta_sum[layer_idx] += (z * y).sum(-1) / ((z * z).sum(-1) + config.beta_ridge)
    beta = beta_sum / len(samples)

    metadata = {
        "model": getattr(model, "name_or_path", None),
        "num_samples": len(samples),
        "config": asdict(config),
    }
    return FASKVDirections(mu=mu, beta=beta, span_layers=span_layers, metadata=metadata)


# ------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description="Calibrate FAS-KV directions for a model.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True, help="Output .safetensors file")
    parser.add_argument("--n-per-source", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=CalibrationConfig.max_length)
    parser.add_argument("--delta", type=float, default=CalibrationConfig.delta, help="delta in log(alpha + delta)")
    parser.add_argument("--span-layers", type=str, default=None, help="Comma-separated SSP layers to store")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--device", default="cuda", help='"auto" splits the model over all visible GPUs')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model_kwargs = {"dtype": getattr(torch, args.dtype), "attn_implementation": args.attn_implementation}
    if args.device == "auto":
        model = AutoModelForCausalLM.from_pretrained(args.model, device_map="auto", **model_kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs).to(args.device)
    model.eval()
    texts = load_calibration_texts(args.n_per_source)
    span_layers = tuple(int(i) for i in args.span_layers.split(",")) if args.span_layers else None
    directions = calibrate(model, tokenizer, texts, CalibrationConfig(max_length=args.max_length, delta=args.delta), span_layers)
    directions.metadata["sources"] = {k: len(v) for k, v in texts.items()}
    directions.save(args.output)
    print(json.dumps({"output": args.output, "layers": directions.num_layers, **directions.metadata}, indent=2))


if __name__ == "__main__":
    main()
