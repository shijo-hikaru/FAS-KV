import torch
from conftest import random_directions
from transformers import DynamicCache

from fas_kv import FASKVPress, SpanTokenizer, propagate_span_max


class PieceTokenizer:
    """Minimal tokenizer stub exposing the vocabulary pieces used by SpanTokenizer."""

    def __init__(self, pieces, special=()):
        self.pieces = list(pieces)
        self.all_special_ids = list(special)

    def __len__(self):
        return len(self.pieces)

    def convert_ids_to_tokens(self, ids):
        return [self.pieces[i] for i in ids]


VOCAB = ["<s>", "Ġpassword", ":", "ĠA7", "xQ", "91", "Lm", "Z", "ĠNew", "ĠYork", "ĠCity", "Ċ", "▁word", "piece", "aĊ"]


def test_paper_examples():
    tok = SpanTokenizer(PieceTokenizer(VOCAB, special=[0]))
    # [<WB>password, :] [<WB>A7, xQ, 91, Lm, Z]  (paper App. J.1)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7]])
    assert tok.span_ids(ids).tolist() == [[0, 0, 1, 1, 1, 1, 1]]
    # New, York, City form three spans.
    assert tok.span_ids(torch.tensor([[8, 9, 10]])).tolist() == [[0, 1, 2]]


def test_boundary_rules():
    tok = SpanTokenizer(PieceTokenizer(VOCAB, special=[0]))
    # ":" | <s> xQ | Ċ | 91 aĊ | Lm | ▁word piece
    # A special token or a piece starting with Ċ starts a span; the token after a piece
    # containing Ċ starts a span; SentencePiece "▁" starts a span and continuations join it.
    ids = torch.tensor([[2, 0, 4, 11, 5, 14, 6, 12, 13]])
    assert tok.span_ids(ids).tolist() == [[0, 1, 1, 2, 3, 3, 4, 5, 5]]


def test_propagate_span_max():
    scores = torch.tensor([[[0.19, 0.24, 0.12, 0.08, 0.10, 0.07, 0.21]]])
    spans = torch.tensor([[0, 1, 2, 2, 2, 2, 3]])
    out = propagate_span_max(scores, spans, tie_break=0.0)
    torch.testing.assert_close(out, torch.tensor([[[0.19, 0.24, 0.12, 0.12, 0.12, 0.12, 0.21]]]))
    # Tie breaking orders the members of a span by their own score without moving the span.
    out = propagate_span_max(scores, spans)
    assert out[0, 0, 2] > out[0, 0, 4] > out[0, 0, 3] > out[0, 0, 5]
    assert (out[0, 0, 2:6] - 0.12).abs().max() < 1e-4


def test_ssp_only_changes_selected_layers(tiny_model):
    directions = random_directions(tiny_model)  # stored span layers: (1,)
    tokenizer = PieceTokenizer(["Ġw" if i % 3 == 0 else "x" for i in range(256)])
    input_ids = torch.randint(0, 256, (1, 240))
    kept = {}
    for ssp in (False, True):
        press = FASKVPress(directions=directions, compression_ratio=0.6, span_propagation=ssp, tokenizer=tokenizer)
        cache = DynamicCache()
        with torch.no_grad(), press(tiny_model):
            tiny_model.model(input_ids=input_ids, past_key_values=cache, use_cache=True)
        kept[ssp] = [layer.keys for layer in cache.layers]
    assert torch.equal(kept[False][0], kept[True][0])
    assert torch.equal(kept[False][2], kept[True][2])
    assert not torch.equal(kept[False][1], kept[True][1])
