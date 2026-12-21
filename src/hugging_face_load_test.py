"""
Bridge with Hugging Face: Loads the weights from a real Llama in our LabForCausalLM implementation.

Since the module names are the same that in the LlamaForCausalLM, the state_dict from HF will
load the same way, without renaming any key. Therefore, if the logits are similar to the
'transformers' (~1e-4), our blocks are not the same but they are Llama.

Supported: model_type 'llama' (SmolLM2, TinyLlama, Llama 2).
"""

from __future__ import annotations

from .config import ModelConfig
from .model import LabForCausalLM


def config_from_hf(hf) -> ModelConfig:
    """Translates the config.json of the HF to the ModelConfig: Almost all the keys are the same."""

    if hf.model_type != "llama":
        raise NotImplementedError(
            f"model_type '{hf.model_type}' is not supported (only Llama)"
        )

    # transformers 4.x: rope_there + rope_scaling.
    # transformers 5.x: rope_parameters
    rope = dict(
        getattr(hf, "rope_parameters", None) or getattr(hf, "rope_scaling", None) or {}
    )
    rope_type = rope.get("rope_type", rope.get("type", "default"))
    if rope_type != "default":
        raise NotImplementedError(f"rope_type '{rope_type}' not implemented")

    head_dim = getattr(hf, "head_dim", None) or hf.hidden_size // hf.num_attention_heads
    assert head_dim * hf.num_attention_heads == hf.hidden_size, "Not standard head_dim"

    return ModelConfig(
        vocab_size=hf.vocab_size,
        max_position_embeddings=hf.max_position_embeddings,
        num_hidden_layers=hf.num_hidden_layers,
        hidden_size=hf.hidden_size,
        num_attention_heads=hf.num_attention_heads,
        num_key_value_heads=hf.num_key_value_heads,
        intermediate_size=hf.intermediate_size,
        hidden_act=hf.hidden_act,
        attention_bias=bool(getattr(hf, "attention_bias", False)),
        mlp_bias=bool(getattr(hf, "mlp_bias", False)),
        tie_word_embeddings=bool(hf.tie_word_embeddings),
        rope_theta=float(rope.get("rope_theta") or getattr(hf, "rope_theta", 10000.0)),
        norm_eps=hf.rms_norm_eps,
        # These are params that HF defines in the class (LlamaForCausalLM), here are puzzle pieces
        attn_type="mha",
        position_embedding_type="rope",
        norm_type="rmsnorm",
        norm_position="pre",
        mlp_type="gated",
    )


def from_hf_llama(
    hf_model, max_position_embeddings: int | None = None
) -> LabForCausalLM:
    """LabForCausalLM with the weights from one LlamaForCausalLM already loaded. strict=True: if
    any key is not equal, this will fail. max_position_embeddings cuts the RoPE buffers.
    """

    cfg = config_from_hf(hf_model.config)
    if max_position_embeddings:
        cfg.max_position_embeddings = max_position_embeddings

    model = LabForCausalLM(cfg)
    state = dict(hf_model.state_dict())
    if cfg.tie_word_embeddings:
        state.setdefault("lm_head.weight", state["model.embed_tokens.weight"])

    model.load_state_dict(state, strict=True)
    return model.eval()
