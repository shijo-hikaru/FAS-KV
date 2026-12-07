import math

import torch

from fas_kv.calibration import (
    CalibrationConfig,
    _capture_layers,
    _centered_keys,
    _oracle_target,
    _ridge_direction,
    calibrate,
    split_context_future,
)
from fas_kv.rope import inv_freq_by_layer, rotate


def test_split_context_future():
    cfg = CalibrationConfig()
    assert split_context_future(4224, cfg) == (4096, 128)
    assert split_context_future(256, cfg) == (128, 128)
    assert split_context_future(200, cfg) == (100, 100)
    assert split_context_future(128, cfg) == (64, 64)  # short documents: T_min = L // 2
    assert split_context_future(6, cfg) is None


def test_oracle_target_matches_model_attention(tiny_model):
    """alpha recomputed from captured q/k equals the model's own attention weights."""
    cfg = CalibrationConfig(n_sink=4, delta=1e-6)
    ids = torch.randint(0, 256, (1, 160))
    boundary = 120
    with torch.no_grad():
        out = tiny_model(input_ids=ids, output_attentions=True, use_cache=False)
    kv_heads = tiny_model.config.num_key_value_heads
    for layer_idx, capture in _capture_layers(tiny_model, ids, boundary):
        attn = out.attentions[layer_idx][0, :, boundary:, :].double()  # (q_heads, H, L)
        alpha = attn.reshape(kv_heads, -1, *attn.shape[1:]).mean(dim=(1, 2))[:, cfg.n_sink : boundary]
        y = torch.log(alpha + cfg.delta)
        y = y - y.mean(-1, keepdim=True)
        torch.testing.assert_close(_oracle_target(capture, boundary, cfg).double(), y, atol=1e-4, rtol=1e-4)


def test_ridge_direction_recovers_linear_target():
    torch.manual_seed(0)
    x = torch.randn(2, 5000, 16)
    w = torch.randn(2, 16)
    y = torch.einsum("hnd,hd->hn", x, w)
    got = _ridge_direction(x, y, ridge_rel=1e-6)
    torch.testing.assert_close(got.float(), w / w.norm(dim=-1, keepdim=True), atol=1e-4, rtol=1e-4)


def test_calibrate_end_to_end(tiny_model):
    torch.manual_seed(0)
    cfg = CalibrationConfig(max_length=400, future_tokens=32, min_context=64)

    class Tok:
        def __call__(self, text, return_tensors=None, add_special_tokens=True):
            ids = torch.tensor([[ord(c) % 256 for c in text]])
            return type("Enc", (), {"input_ids": ids})

    texts = ["".join(chr(97 + (i * j) % 26) for j in range(300 + 20 * i)) for i in range(4)]
    directions = calibrate(tiny_model, Tok(), texts, cfg, span_layers=(1,), progress=False)
    cfg_model = tiny_model.config
    assert directions.mu.shape == (cfg_model.num_hidden_layers, cfg_model.num_key_value_heads, cfg_model.head_dim)
    torch.testing.assert_close(directions.mu.norm(dim=-1), torch.ones(directions.mu.shape[:2]))
    assert torch.isfinite(directions.beta).all()
    assert directions.metadata["num_samples"] == 4

    # beta is the mean of per-sample 1-D ridge fits along R(T_m) mu: recompute for one layer.
    inv_freq = inv_freq_by_layer(tiny_model)
    betas = []
    for text in texts:
        ids = Tok()(text).input_ids[:, : cfg.max_length]
        boundary = split_context_future(ids.shape[1], cfg)[0]
        capture = dict(_capture_layers(tiny_model, ids, boundary))[0]
        y = _oracle_target(capture, boundary, cfg).double()
        z = torch.einsum("hnd,hd->hn", _centered_keys(capture, boundary, cfg).double(),
                         rotate(directions.mu[0].double(), boundary, inv_freq[0]))
        betas.append((z * y).sum(-1) / ((z * z).sum(-1) + cfg.beta_ridge))
    torch.testing.assert_close(directions.beta[0].double(), torch.stack(betas).mean(0), atol=1e-4, rtol=1e-4)
    assert not math.isnan(float(directions.beta.sum()))
