import torch
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from fas_kv.rope import inv_freq_by_layer, language_model, rotate, rotation_matrix


def test_rotate_matches_model_rope(tiny_model):
    lm = language_model(tiny_model)
    head_dim = tiny_model.config.head_dim
    x = torch.randn(1, 2, 7, head_dim)
    positions = torch.tensor([[0, 1, 5, 100, 511, 2048, 4000]])
    cos, sin = lm.rotary_emb(x, positions)
    expected, _ = apply_rotary_pos_emb(x, x, cos, sin)
    inv_freq = inv_freq_by_layer(tiny_model)[0]
    scale = float(lm.rotary_emb.attention_scaling)  # the model's cos/sin include this factor
    for j, p in enumerate(positions[0].tolist()):
        got = scale * rotate(x[:, :, j].double(), p, inv_freq)
        torch.testing.assert_close(got.float(), expected[:, :, j], atol=1e-4, rtol=1e-4)


def test_rotation_is_orthogonal_and_invertible(tiny_model):
    inv_freq = inv_freq_by_layer(tiny_model)[0]
    r = rotation_matrix(1234, inv_freq)
    torch.testing.assert_close(r @ r.T, torch.eye(r.shape[0], dtype=r.dtype))
    torch.testing.assert_close(rotation_matrix(-1234, inv_freq), r.T)
    x = torch.randn(3, r.shape[0], dtype=torch.float64)
    torch.testing.assert_close(rotate(rotate(x, 1234, inv_freq), -1234, inv_freq), x)


def test_boundary_frame_preserves_inner_products(tiny_model):
    """(k_i^post)^T R(T) w = (R(i - T) k_i^pre)^T w, i.e. only relative phases matter."""
    inv_freq = inv_freq_by_layer(tiny_model)[0].double()
    d = 2 * inv_freq.numel()
    k_pre, w = torch.randn(d, dtype=torch.float64), torch.randn(d, dtype=torch.float64)
    i, T = 37, 900
    lhs = rotate(k_pre, i, inv_freq) @ rotate(w, T, inv_freq)
    rhs = rotate(k_pre, i - T, inv_freq) @ w
    torch.testing.assert_close(lhs, rhs)
