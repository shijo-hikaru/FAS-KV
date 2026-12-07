"""Boundary rotations for rotary position embeddings (RoPE).

FAS-KV stores one direction per (layer, KV head) in a *boundary-relative* frame
(paper Sec. 3).  At an eviction boundary ``T`` the direction is
transported to the post-RoPE frame with ``R(T)``; during calibration a fitted
post-RoPE direction is brought back to the canonical frame with ``R(-T)``.

We follow the Hugging Face ``rotate_half`` convention, so that ``rotate(x, t)``
equals ``apply_rotary_pos_emb`` at position ``t``.  Only the model's ``inv_freq``
is used: the rotation is orthogonal and any RoPE attention scaling only rescales
vectors, which does not change the ranking.
"""

from __future__ import annotations

import torch
from torch import nn


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def rotate(x: torch.Tensor, position: int | float, inv_freq: torch.Tensor) -> torch.Tensor:
    """Apply ``R(position)`` to vectors ``x`` of shape ``(..., head_dim)``.

    A negative ``position`` applies the inverse rotation.  Angles are computed in
    float64 so that large positions (e.g. 128K) stay accurate.
    """
    if 2 * inv_freq.numel() != x.shape[-1]:
        raise ValueError(f"inv_freq has {inv_freq.numel()} frequencies but head_dim is {x.shape[-1]}")
    angles = float(position) * inv_freq.to(device=x.device, dtype=torch.float64)
    angles = torch.cat([angles, angles], dim=-1)
    cos = angles.cos().to(x.dtype)
    sin = angles.sin().to(x.dtype)
    return x * cos + rotate_half(x) * sin


def rotation_matrix(position: int | float, inv_freq: torch.Tensor, dtype=torch.float64) -> torch.Tensor:
    """Dense ``R(position)`` such that ``rotate(x, p) == x @ rotation_matrix(p).T``."""
    dim = 2 * inv_freq.numel()
    eye = torch.eye(dim, dtype=dtype, device=inv_freq.device)
    # Row i of rotate(eye) is R e_i, i.e. column i of R.
    return rotate(eye, position, inv_freq).T


def _layer_type(attention: nn.Module, config) -> str | None:
    layer_type = getattr(attention, "attention_type", None) or getattr(attention, "layer_type", None)
    if isinstance(layer_type, str):
        return layer_type
    layer_types = getattr(config, "layer_types", None)
    layer_idx = getattr(attention, "layer_idx", None)
    if layer_types is not None and isinstance(layer_idx, int) and layer_idx < len(layer_types):
        return str(layer_types[layer_idx])
    return None


def language_model(model: nn.Module) -> nn.Module:
    """Return the decoder stack (``model.model`` or ``model.model.language_model``)."""
    inner = getattr(model, "model", model)
    return getattr(inner, "language_model", inner)


def inv_freq_by_layer(model: nn.Module) -> dict[int, torch.Tensor]:
    """Collect the RoPE ``inv_freq`` used by every attention layer of ``model``.

    Handles models with one rotary embedding (Llama, Qwen) as well as models whose
    rotary module keeps one ``<layer_type>_inv_freq`` buffer per attention type
    (e.g. Gemma 3 sliding / full attention).
    """
    lm = language_model(model)
    rotary = getattr(lm, "rotary_emb", None)
    if rotary is None:
        raise RuntimeError("Could not find the model's rotary embedding (expected `rotary_emb`).")
    config = getattr(lm, "config", getattr(model, "config", None))
    out: dict[int, torch.Tensor] = {}
    for layer in lm.layers:
        attention = layer.self_attn
        layer_type = _layer_type(attention, config)
        source = rotary
        if layer_type == "sliding_attention" and getattr(lm, "rotary_emb_local", None) is not None:
            source = lm.rotary_emb_local  # older Gemma 3 implementations keep a separate local RoPE
        inv_freq = getattr(source, f"{layer_type}_inv_freq", None) if layer_type else None
        if not isinstance(inv_freq, torch.Tensor):
            inv_freq = getattr(source, "inv_freq", None)
        if not isinstance(inv_freq, torch.Tensor):
            raise RuntimeError(f"No RoPE inv_freq found for layer {attention.layer_idx} (type={layer_type!r}).")
        out[int(attention.layer_idx)] = inv_freq.detach().to("cpu", torch.float64).clone()
    return out
