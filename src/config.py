"""
Configuration: each model and each run born from one YAML file.

The YAML should have two sections: "model" and "train", which will be mapped 1:1
to the dataclasses from bottom.

By the way, every field can be overwritten in the future from the terminal:
    e.g. --set model.attn=mla model.n_layer=6 train.seed=2

This way yo can do ablations without duplicating YAMLs.
"""

from __future__ import annotations

import ast
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class ModelConfig:
    # --- Sizes --
    vocab_size: int = 0  # 0 = It will read from meta.json from the dataset
    max_position_embeddings: int = 256  # Max context (T)
    num_hidden_layers: int = 4
    hidden_size: int = 128  # d_model (C)
    num_attention_heads: int = 4  # Query heads
    num_key_value_heads: int = (
        0  # 0 = num_attention_heads (MHA) | 1 = MQA | 1 < g < n_head = GQA
    )
    intermediate_size: int = 0  # 0 = automatic (4C for gelu, 8C/3 for gated)
    hidden_act: str = "gelu"  # "gelu" | "silu" | "relu"
    attention_bias: bool = (
        False  # Bias in q/k/v/o (GPT-2: True, Llama: False, Qwen2: only qkv)
    )
    mlp_bias: bool = False
    tie_word_embeddings: bool = True  # embed_tokens and lm_head share weights
    dropout: float = 0.0

    # --- Puzzle parts ---
    attn_type: str = (
        "mha"  # "mha" (MHA/MQA/GOA) depending on num_key_value_heads | "mla"
    )
    attn_implementation: str = "sdpa"  # HF name: "eager" (manual equation) | "sdpa"
    position_embedding_type: str = (
        "learned"  # "learned" | "sinusoidal" | "rope" | "alibi" | "none"
    )
    rope_theta: float = 10000.0
    norm_type: str = "layernorm"  # "layernorm" | "rmsnorm"
    norm_eps: float = 1e-5  # layer_norm_eps | rms_norm_eps
    norm_position: str = "pre"  # "pre" | "post" (paper 2017)
    mlp_type: str = "mlp"  # "mlp" (GPT-2) | "gated" (Llama: SwiGLU with silu) | "moe"
    num_loops: int = 1  # >1 = transformer "looped": Reuse the layers N times

    # --- MLA (DeepSeekV2) ---
    kv_lora_rank: int = 0  # Compressed latent dimension c_kv: 0 = hidden_size // 4
    qk_rope_head_dim: int = 0  # Decoupled RoPE dimensions per head: 0 = head_dim // 2

    # --- MoE (Mixtral / Qwen-MoE HF names) ---
    num_local_experts: int = 4
    num_experts_per_tok: int = 2
    moe_intermediate_size: int = 0  # 0 = intermediate_size // num_experts_per_tok
    router_aux_loss_coef: float = 0.01

    def __post_init__(self):
        if self.num_key_value_heads == 0:
            self.num_key_value_heads = self.num_attention_heads

        assert self.hidden_size % self.num_attention_heads == 0, (
            "hidden_size must be divisible with num_attention_heads"
        )
        assert self.num_attention_heads % self.num_key_value_heads == 0, (
            "num_attention_heads must be multiple of num_key_value_heads"
        )

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    # --- config.json (Huggin Face) ---
    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def from_json(cls, path: str | Path) -> ModelConfig:
        return _build(cls, json.loads(Path(path).read_text()))


@dataclass
class TrainConfig:
    run_name: str = "run"
    dataset: str = "shakespeare_char"
    data_dir: str = "data"
    out_dir: str = "runs"
    seed: int = 1337
    eval_seed: int = 1234  # Fixes the validation windows, so all runs are compared on the same tokens
    device: str = "auto"  # "auto" | "cuda" | "cpu" | "mps"
    dtype: str = "auto"  # "auto" -> bf16 for RTX 3060
    compile: bool = False  # torch.compile: only on Linux/WSL2
    batch_size: int = 32
    grad_accum: int = 1
    max_iters: int = 2000
    lr: float = 1e-3
    min_lr: float = 1e-4
    warmup_iters: int = 100
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    eval_interval: int = 250
    eval_batches: int = 50  # Fixed validation batches
    gpu_peak_tflops: float = 0.0  # For MFU, 0 = deactivated.
    wandb_project: str = ""  # "" = without Weights &Biases (only log.jsonl)


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Config:
        return cls(
            model=_build(ModelConfig, d.get("model", {})),
            train=_build(TrainConfig, d.get("train", {})),
        )


def _build(data_class, values: dict) -> ModelConfig | TrainConfig:
    unknown = set(values) - {f.name for f in fields(data_class)}
    if unknown:
        raise ValueError(f"Unknown fields in {data_class.__name__}: {sorted(unknown)}")

    return data_class(**values)


def apply_overrides(cfg: Config, overrides: list[str] | None) -> Config:
    """Applies overrides 'section.key=value', e.g. 'model.num_hidden_layers=6'."""

    d = cfg.to_dict()
    model = d["model"]
    # MHA means "same as the query heads", so it must follow them if they change.
    is_mha = model["num_key_value_heads"] == model["num_attention_heads"]
    overridden = set()

    for item in overrides or []:
        key, _, raw = item.partition("=")
        section, _, name = key.partition(".")
        target = d.get(section)

        if target is None or name not in target:
            raise ValueError(f"Invalid override '{item}'. Use section.key=value")

        current = target[name]
        if isinstance(current, bool):  # Before of int, isinstance(True, int) is True
            target[name] = raw.lower() in ("1", "true", "yes")
        elif isinstance(current, (int, float)):
            target[name] = type(current)(
                ast.literal_eval(raw)
            )  # Eval without security issues
        else:
            target[name] = raw

        overridden.add(key)

    if is_mha and "model.num_key_value_heads" not in overridden:
        model["num_key_value_heads"] = 0  # __post_init__ resolves it again

    return Config.from_dict(d)  # It reconstructs the value to validate again.


def load_config(path: str | Path, overrides: list[str] | None = None) -> Config:
    """Loads the config from a YAML file and constructs the Config object"""
    with open(path) as f:
        cfg = Config.from_dict(yaml.safe_load(f) or {})
    return apply_overrides(cfg, overrides)
