"""Storage format for calibrated FAS-KV directions.

A calibration produces, for every layer ``l`` and KV head ``h``, the scaled
canonical direction

    w^{FAS,can}_{l,h} = beta^{fit}_{l,h} * mu_{l,h},

where ``mu`` is the unit-norm shared direction in the boundary-relative frame and
``beta`` is its fitted scale.  Optionally the calibrated span-propagation layer set
``L_span`` is stored alongside.

Files are plain ``safetensors`` with JSON metadata, so they can be inspected and
loaded without this package.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

FORMAT_VERSION = "1"


@dataclass
class FASKVDirections:
    """Calibrated FAS-KV state for one model checkpoint.

    Attributes
    ----------
    mu : torch.Tensor
        Unit-norm canonical directions, shape ``(num_layers, num_kv_heads, head_dim)``.
    beta : torch.Tensor
        Fitted scales, shape ``(num_layers, num_kv_heads)``.
    span_layers : tuple[int, ...] | None
        Calibrated layer set for Selective Span Propagation, if available.
    metadata : dict
        Free-form provenance (model name, calibration data, hyper-parameters, ...).
    """

    mu: torch.Tensor
    beta: torch.Tensor
    span_layers: tuple[int, ...] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.mu.ndim != 3:
            raise ValueError(f"mu must have shape (layers, kv_heads, head_dim), got {tuple(self.mu.shape)}")
        if self.beta.shape != self.mu.shape[:2]:
            raise ValueError(f"beta must have shape {tuple(self.mu.shape[:2])}, got {tuple(self.beta.shape)}")
        self.mu = self.mu.float().contiguous()
        self.beta = self.beta.float().contiguous()
        if self.span_layers is not None:
            self.span_layers = tuple(int(i) for i in self.span_layers)

    @property
    def num_layers(self) -> int:
        return int(self.mu.shape[0])

    @property
    def num_kv_heads(self) -> int:
        return int(self.mu.shape[1])

    @property
    def head_dim(self) -> int:
        return int(self.mu.shape[2])

    def canonical(self, layer_idx: int) -> torch.Tensor:
        """``w^{FAS,can} = beta * mu`` for one layer, shape ``(num_kv_heads, head_dim)``."""
        return self.mu[layer_idx] * self.beta[layer_idx].unsqueeze(-1)

    # ------------------------------------------------------------------ I/O
    def save(self, path: str | Path) -> None:
        from safetensors.torch import save_file

        meta = {
            "format": "fas-kv-directions",
            "format_version": FORMAT_VERSION,
            "span_layers": json.dumps(list(self.span_layers) if self.span_layers is not None else None),
            "boundary_relative": "true",
            "metadata": json.dumps(self.metadata, sort_keys=True),
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file({"mu": self.mu, "beta": self.beta}, str(path), metadata=meta)

    @classmethod
    def load(cls, path: str | Path) -> "FASKVDirections":
        from safetensors import safe_open

        with safe_open(str(path), framework="pt") as f:
            meta = f.metadata() or {}
            mu = f.get_tensor("mu")
            beta = f.get_tensor("beta")
        if meta.get("format") != "fas-kv-directions":
            raise ValueError(f"{path} is not a FAS-KV directions file")
        if not json.loads(meta.get("boundary_relative", "true")):
            raise ValueError(f"{path} holds directions without boundary canonicalization, which FAS-KV does not use")
        span_layers = json.loads(meta.get("span_layers", "null"))
        return cls(
            mu=mu,
            beta=beta,
            span_layers=tuple(span_layers) if span_layers is not None else None,
            metadata=json.loads(meta.get("metadata", "{}")),
        )

    @classmethod
    def from_pretrained(cls, name_or_path: str | Path, filename: str = "fas_kv_directions.safetensors"):
        """Load from a local file, a local directory, or a Hugging Face Hub repository."""
        path = Path(name_or_path)
        if path.is_file():
            return cls.load(path)
        if path.is_dir():
            return cls.load(path / filename)
        from huggingface_hub import hf_hub_download

        return cls.load(hf_hub_download(repo_id=str(name_or_path), filename=filename))

    def with_span_layers(self, span_layers) -> "FASKVDirections":
        return FASKVDirections(
            self.mu,
            self.beta,
            tuple(span_layers) if span_layers is not None else None,
            dict(self.metadata),
        )
