"""FAS-KV press for kvpress.

Scoring at an eviction boundary ``T`` (paper Sec. 4):

    w^FAS_{l,h}(T) = R(T) w^{FAS,can}_{l,h}            transport the canonical direction to the boundary
    a^_{l,h,i}     = (k^post_{l,h,i})^T w^FAS_{l,h}(T)   one projection per cached key
    s_i            = gamma * a^_i + log(||v_i||_2 + eps) score (paper default gamma = 0.1)

The first ``n_sink`` tokens are always kept; the remaining budget is filled by Top-K on ``s``.  With Selective Span
Propagation (SSP), at the calibrated layers ``L_span`` every token receives the maximum score of its
tokenizer-defined lexical span before Top-K.

No attention matrix and no query is needed, so the press works with FlashAttention / SDPA kernels.
"""

from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from kvpress import ScorerPress
from torch import nn

from fas_kv.directions import FASKVDirections
from fas_kv.rope import inv_freq_by_layer, language_model, rotate
from fas_kv.spans import SpanTokenizer, propagate_span_max

logger = logging.getLogger(__name__)


@dataclass
class FASKVPress(ScorerPress):
    """Query-free KV-cache eviction with a shared future-attention direction.

    Parameters
    ----------
    directions : FASKVDirections
        Calibrated canonical directions for the model (see ``fas_kv.calibration``).
    directions_source : str, optional
        Where the directions were loaded from (recorded for provenance only).
    compression_ratio : float
        Fraction of the prefilled KV entries to remove, ``K = floor((1 - r) T)``.
    gamma : float, default 0.1
        Weight of the shared-direction term, ``s = gamma * a^ + log(||v|| + eps)``.
    n_sink : int, default 4
        Number of initial tokens that are always retained.
    epsilon : float, default 1e-6
        Stabiliser inside the value-norm logarithm.
    span_propagation : bool, default False
        Enable Selective Span Propagation (SSP) at ``span_layers``.
    span_layers : tuple[int, ...] | None
        Layers at which SSP is applied.  ``None`` uses the layer set stored with ``directions``.
    tokenizer : optional
        Tokenizer used to build lexical spans for SSP.  If omitted it is loaded with
        ``AutoTokenizer.from_pretrained(model.name_or_path)`` on first use.
    """

    directions: FASKVDirections | None = field(default=None, repr=False)
    directions_source: str | None = None
    compression_ratio: float = 0.0
    gamma: float = 0.1
    n_sink: int = 4
    epsilon: float = 1e-6
    span_propagation: bool = False
    span_layers: tuple[int, ...] | None = None
    tokenizer: Any = field(default=None, repr=False)
    projection_chunk_size: int = 32768

    _inv_freq: dict[int, torch.Tensor] = field(default_factory=dict, init=False, repr=False)
    _span_tokenizer: SpanTokenizer | None = field(default=None, init=False, repr=False)
    _input_ids: torch.Tensor | None = field(default=None, init=False, repr=False)
    _span_ids: torch.Tensor | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        super().__post_init__()
        if self.directions is None:
            raise ValueError("FASKVPress requires calibrated `directions` (see FASKVPress.from_pretrained).")
        if self.gamma <= 0:
            raise ValueError("gamma must be positive")
        if self.n_sink < 0:
            raise ValueError("n_sink must be non-negative")
        if self.span_propagation and self.resolved_span_layers is None:
            raise ValueError("span_propagation=True requires `span_layers` (none stored with the directions).")

    # ----------------------------------------------------------------- loading
    @classmethod
    def from_pretrained(cls, name_or_path: str | Path, **kwargs) -> "FASKVPress":
        """Build a press from a directions file, directory or Hugging Face Hub repo."""
        directions = FASKVDirections.from_pretrained(name_or_path)
        return cls(directions=directions, directions_source=str(name_or_path), **kwargs)

    @property
    def resolved_span_layers(self) -> tuple[int, ...] | None:
        return self.span_layers if self.span_layers is not None else self.directions.span_layers

    # ------------------------------------------------------- model integration
    def post_init_from_model(self, model: nn.Module) -> None:
        self._inv_freq = inv_freq_by_layer(model)
        lm = language_model(model)
        if len(lm.layers) != self.directions.num_layers:
            raise ValueError(
                f"Directions were calibrated for {self.directions.num_layers} layers, model has {len(lm.layers)}."
            )
        if self.span_propagation and self._span_tokenizer is None:
            tokenizer = self.tokenizer
            if tokenizer is None:
                from transformers import AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(model.name_or_path)
            self._span_tokenizer = SpanTokenizer(tokenizer)

    @contextlib.contextmanager
    def __call__(self, model: nn.Module):
        """Register the kvpress compression hooks (and, for SSP, an input-id hook).

        SSP needs the token ids of the prefilled sequence.  They are captured from the input-embedding layer, so the
        standard kvpress pipeline can be used without modification.
        """
        handle = None
        if self.span_propagation:
            embeddings = language_model(model).get_input_embeddings()
            handle = embeddings.register_forward_pre_hook(self._capture_input_ids)
        try:
            with super().__call__(model):
                yield
        finally:
            if handle is not None:
                handle.remove()
            self._input_ids = None
            self._span_ids = None

    def _capture_input_ids(self, module: nn.Module, args) -> None:
        self._input_ids = args[0]
        self._span_ids = None

    # ----------------------------------------------------------------- scoring
    @staticmethod
    def boundary_position(keys: torch.Tensor, kwargs: dict) -> int:
        """Position ``T`` of the eviction boundary, i.e. the number of cached positions."""
        for name in ("cache_position", "position_ids"):
            positions = kwargs.get(name) if isinstance(kwargs, dict) else None
            if isinstance(positions, torch.Tensor) and positions.numel() > 0:
                return int(positions.max().item()) + 1
        return int(keys.shape[2])

    def boundary_direction(self, layer_idx: int, boundary: int, device: torch.device) -> torch.Tensor:
        """``w^FAS(T) = R(T) w^{FAS,can}`` for one layer, shape ``(kv_heads, head_dim)``, float32."""
        if not self._inv_freq:
            raise RuntimeError("The press has not been attached to a model (use `with press(model):`).")
        # The rotation is a few hundred float64 values: computing it where the directions are stored (CPU) and
        # moving only the result avoids a dozen tiny float64 kernel launches per layer on the GPU.
        canonical = self.directions.canonical(layer_idx).to(dtype=torch.float64)
        canonical = rotate(canonical, boundary, self._inv_freq[layer_idx].to(canonical.device))
        return canonical.float().to(device)

    def _project(self, keys: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
        """``keys @ direction`` per head in float32, chunked over the sequence to bound memory."""
        b, h, _, d = keys.shape
        direction = direction.unsqueeze(-1)  # (heads, head_dim, 1)
        chunks = []
        for start in range(0, keys.shape[2], self.projection_chunk_size):
            src = keys[:, :, start : start + self.projection_chunk_size].transpose(0, 1)
            block = torch.empty(src.shape, dtype=torch.float32, device=keys.device).copy_(src)  # (heads, batch, n, d)
            chunks.append(torch.bmm(block.view(h, -1, d), direction).view(h, b, -1).transpose(0, 1))
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=-1)

    def _current_span_ids(self, seq_len: int) -> torch.Tensor:
        if self._input_ids is None or self._span_tokenizer is None:
            raise RuntimeError("SSP requires the input ids of the prefill; use the press as a context manager.")
        if self._span_ids is None:
            self._span_ids = self._span_tokenizer.span_ids(self._input_ids)
        if self._span_ids.shape[-1] != seq_len:
            raise RuntimeError(
                f"Captured {self._span_ids.shape[-1]} input ids but the cache holds {seq_len} positions. "
                "SSP supports single-pass prefill compression."
            )
        return self._span_ids

    def score(
        self,
        module: nn.Module,
        hidden_states: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attentions: torch.Tensor,
        kwargs: dict,
    ) -> torch.Tensor:
        layer_idx = int(module.layer_idx)
        seq_len = keys.shape[2]
        if seq_len <= self.n_sink:
            return torch.full(keys.shape[:3], torch.inf, device=keys.device)

        boundary = self.boundary_position(keys, kwargs)
        direction = self.boundary_direction(layer_idx, boundary, keys.device)
        scores = self.gamma * self._project(keys[:, :, self.n_sink :], direction)  # gamma * a^_i
        # + log(||v|| + eps); dtype=float32 upcasts inside the reduction kernel (no float32 copy of the values)
        log_norm = torch.linalg.vector_norm(values[:, :, self.n_sink :], dim=-1, dtype=torch.float32)
        scores = scores + log_norm.add(self.epsilon).log()

        if self.span_propagation and layer_idx in self.resolved_span_layers:
            span_ids = self._current_span_ids(seq_len)[:, self.n_sink :]
            scores = propagate_span_max(scores, span_ids)

        sink = torch.full((*scores.shape[:2], self.n_sink), torch.inf, dtype=scores.dtype, device=scores.device)
        return torch.cat([sink, scores], dim=-1)
