import math

import pytest
import torch
from conftest import random_directions
from transformers import DynamicCache

from fas_kv import FASKVPress
from fas_kv.rope import inv_freq_by_layer, rotate


def _prefill(model, press, input_ids):
    cache = DynamicCache()
    with press(model):
        model.model(input_ids=input_ids, past_key_values=cache, use_cache=True)
    return cache


def _reference_scores(model, input_ids, directions, gamma=0.1, n_sink=4, eps=1e-6):
    """The paper's score, s = gamma * k^T R(T) w_can + log(||v|| + eps), written out independently of the press."""
    cache = DynamicCache()
    with torch.no_grad():
        model.model(input_ids=input_ids, past_key_values=cache, use_cache=True)
    T = input_ids.shape[1]
    inv_freq = inv_freq_by_layer(model)
    out = []
    for layer_idx in range(model.config.num_hidden_layers):
        keys, values = cache.layers[layer_idx].keys.double(), cache.layers[layer_idx].values.double()
        w = rotate(directions.canonical(layer_idx).double(), T, inv_freq[layer_idx])  # R(T) w_can
        a_hat = torch.einsum("bhnd,hd->bhn", keys, w)
        s = gamma * a_hat + torch.log(values.norm(dim=-1) + eps)
        s[..., :n_sink] = math.inf
        out.append(s)
    return out


@pytest.mark.parametrize("gamma", [0.1, 1.0])
def test_score_matches_paper_formula(tiny_model, gamma):
    directions = random_directions(tiny_model)
    press = FASKVPress(directions=directions, compression_ratio=0.5, gamma=gamma)
    input_ids = torch.randint(0, 256, (1, 300))
    expected = _reference_scores(tiny_model, input_ids, directions, gamma=gamma)

    captured = {}
    original = press.score

    def spy(module, *args):
        s = original(module, *args)
        captured[module.layer_idx] = s
        return s

    press.score = spy
    with torch.no_grad():
        _prefill(tiny_model, press, input_ids)
    for layer_idx, ref in enumerate(expected):
        got = captured[layer_idx].double()
        assert torch.isinf(got[..., :4]).all()
        torch.testing.assert_close(got[..., 4:], ref[..., 4:], atol=1e-4, rtol=1e-4)


def test_budget_and_sinks(tiny_model):
    press = FASKVPress(directions=random_directions(tiny_model), compression_ratio=0.7)
    T = 333
    with torch.no_grad():
        cache = _prefill(tiny_model, press, torch.randint(0, 256, (1, T)))
    for layer in cache.layers:
        assert layer.keys.shape[2] == int(T * (1 - 0.7))  # K = floor((1 - r) T)


def test_rejects_mismatched_model(tiny_model):
    directions = random_directions(tiny_model)
    directions = type(directions)(mu=directions.mu[:1], beta=directions.beta[:1])
    press = FASKVPress(directions=directions, compression_ratio=0.5)
    with pytest.raises(ValueError, match="calibrated for 1 layers"):
        _prefill(tiny_model, press, torch.randint(0, 256, (1, 50)))


def test_save_load_roundtrip(tmp_path, tiny_model):
    directions = random_directions(tiny_model)
    directions.metadata["model"] = "tiny"
    directions.save(tmp_path / "d.safetensors")
    press = FASKVPress.from_pretrained(tmp_path / "d.safetensors", compression_ratio=0.3)
    torch.testing.assert_close(press.directions.mu, directions.mu)
    torch.testing.assert_close(press.directions.beta, directions.beta)
    assert press.directions.span_layers == (1,)
    assert press.directions.metadata["model"] == "tiny"
    assert "tensor(" not in repr(press)  # repr is recorded in kvpress evaluation configs
