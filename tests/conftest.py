import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

from fas_kv import FASKVDirections


def _tiny(model_cls, config_cls, **extra):
    torch.manual_seed(0)
    config = config_cls(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=4096,
        attn_implementation="eager",
        **extra,
    )
    return model_cls(config).eval()


@pytest.fixture(params=["llama", "qwen3"])
def tiny_model(request):
    if request.param == "llama":
        # Llama-3.1-style frequency scaling exercises a non-trivial inv_freq.
        rope = {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                "original_max_position_embeddings": 512, "rope_theta": 500000.0}
        return _tiny(LlamaForCausalLM, LlamaConfig, rope_parameters=rope)
    return _tiny(Qwen3ForCausalLM, Qwen3Config)


def random_directions(model, seed: int = 0) -> FASKVDirections:
    cfg = model.config
    g = torch.Generator().manual_seed(seed)
    mu = torch.randn(cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim, generator=g)
    mu = mu / mu.norm(dim=-1, keepdim=True)
    beta = torch.rand(cfg.num_hidden_layers, cfg.num_key_value_heads, generator=g) + 0.5
    return FASKVDirections(mu=mu, beta=beta, span_layers=(1,))
