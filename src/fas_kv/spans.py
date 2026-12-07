"""Tokenizer-defined lexical spans and span-score propagation (paper App. J, Algorithm 1).

A token starts a new span when

* it is the first token or a special token,
* its vocabulary piece starts with a word-boundary marker (``Ġ`` / ``▁``) or with a
  printable line-feed / tab byte (``Ċ`` / ``ĉ``) of GPT-2 style byte-level BPE, or
* the preceding piece contains a line-feed / tab byte (``Ċ`` / ``ĉ``) anywhere, or a word-boundary marker
  (``Ġ`` / ``▁``) after its first character, i.e. the boundary falls inside or at the end of that piece.

Otherwise it continues the span of the previous token.  Spans depend only on
token ids, never on the question, answer, attention weights or task labels.
"""

from __future__ import annotations

import torch

WORD_BOUNDARY_MARKERS = ("Ġ", "▁")  # GPT-2 byte-level space, SentencePiece U+2581
LINE_BREAK_MARKERS = ("Ċ", "ĉ")  # GPT-2 byte-level "\n" (U+010A) and "\t" (U+0109)


class SpanTokenizer:
    """Vectorised span-id construction from a Hugging Face tokenizer.

    The tokenizer vocabulary is classified once; span ids for a sequence are then
    obtained with tensor indexing and a cumulative sum, i.e. in ``O(T)``.
    """

    def __init__(self, tokenizer):
        size = len(tokenizer)
        pieces = [str(p) for p in tokenizer.convert_ids_to_tokens(list(range(size)))]
        special = set(int(i) for i in getattr(tokenizer, "all_special_ids", []))
        markers = WORD_BOUNDARY_MARKERS + LINE_BREAK_MARKERS
        self.starts_span = torch.tensor([i in special or p.startswith(markers) for i, p in enumerate(pieces)])
        self.contains_boundary = torch.tensor(
            [
                any(m in p for m in LINE_BREAK_MARKERS) or any(m in p[1:] for m in WORD_BOUNDARY_MARKERS)
                for p in pieces
            ]
        )

    def span_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Span index ``g(i)`` of every token, shape ``(batch, seq_len)``, starting at 0."""
        ids = input_ids.detach().to("cpu", torch.long)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        if ids.numel() and int(ids.max()) >= self.starts_span.numel():
            raise ValueError("input_ids contain ids outside the tokenizer vocabulary")
        new_span = self.starts_span[ids].clone()
        new_span[:, :1] = True
        new_span[:, 1:] |= self.contains_boundary[ids[:, :-1]]
        return new_span.long().cumsum(dim=-1) - 1


def propagate_span_max(scores: torch.Tensor, span_ids: torch.Tensor, tie_break: float = 1e-5) -> torch.Tensor:
    """Replace every score by the maximum score of its span (SSP).

    Parameters
    ----------
    scores : torch.Tensor
        ``(batch, kv_heads, seq_len)`` token scores.
    span_ids : torch.Tensor
        ``(batch, seq_len)`` span index of each token (non-decreasing).
    tie_break : float
        All tokens of a span share the same propagated score.  When the Top-K
        boundary cuts through a span, the tie is broken by each token's own score:
        a perturbation of ``tie_break * mean|s~|`` times the standardised original
        score is added.  It is far below the typical gap between distinct spans.
        Set to 0 to disable.
    """
    ids = span_ids.to(scores.device)[:, None, :].expand_as(scores)
    n_spans = int(span_ids.max()) + 1 if span_ids.numel() else 0
    span_max = torch.full((*scores.shape[:2], n_spans), -torch.inf, dtype=scores.dtype, device=scores.device)
    span_max.scatter_reduce_(2, ids, scores, reduce="amax", include_self=True)
    propagated = span_max.gather(2, ids)
    if tie_break > 0:
        z = (scores - scores.mean(-1, keepdim=True)) / scores.std(-1, keepdim=True).clamp_min(1e-6)
        propagated = propagated + tie_break * propagated.abs().mean(-1, keepdim=True).clamp_min(1e-12) * z
    return propagated
