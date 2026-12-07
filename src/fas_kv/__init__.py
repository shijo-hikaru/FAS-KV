"""FAS-KV: a shared future-attention direction in key space for KV-cache eviction."""

from fas_kv.directions import FASKVDirections
from fas_kv.press import FASKVPress
from fas_kv.spans import SpanTokenizer, propagate_span_max

__all__ = ["FASKVDirections", "FASKVPress", "SpanTokenizer", "propagate_span_max"]
__version__ = "0.1.0"
