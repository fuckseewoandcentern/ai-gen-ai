"""Architecture config for Yuan-0.8B.

The full model is a Llama-style decoder with tied embeddings. The numbers in
``configs/yuan-0.8b.json`` are the source of truth for the 0.8B checkpoint.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = _PACKAGE_ROOT / "configs" / "yuan-0.8b.json"


@dataclass
class YuanConfig:
    vocab_size: int = 50257
    hidden_size: int = 2048
    intermediate_size: int = 6720
    num_hidden_layers: int = 12
    num_attention_heads: int = 16
    num_key_value_heads: int = 16
    max_position_embeddings: int = 2048
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    tie_word_embeddings: bool = True
    bos_token_id: int = 50256
    eos_token_id: int = 50256
    pad_token_id: int = 50256
    unk_token_id: int = 50256
    add_bos_token: bool = False
    name: str = "Yuan-0.8B"

    def __post_init__(self) -> None:
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.intermediate_size <= 0:
            raise ValueError("intermediate_size must be positive")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def num_key_value_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    def parameter_count(self) -> int:
        """Count unique weights. Tied embeddings are counted once."""
        hidden = self.hidden_size
        head_dim = self.head_dim
        kv_dim = self.num_key_value_heads * head_dim
        q_out = self.num_attention_heads * head_dim
        embed = self.vocab_size * hidden
        lm_head = 0 if self.tie_word_embeddings else self.vocab_size * hidden
        attn = hidden * q_out + hidden * kv_dim + hidden * kv_dim + q_out * hidden
        mlp = 3 * hidden * self.intermediate_size
        norms = self.num_hidden_layers * 2 * hidden + hidden
        return embed + lm_head + self.num_hidden_layers * (attn + mlp) + norms

    def hf_dict(self) -> dict:
        """Config dict that llama.cpp's Hugging Face converter accepts."""
        return {
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "hidden_act": "silu",
            "max_position_embeddings": self.max_position_embeddings,
            "rms_norm_eps": self.rms_norm_eps,
            "rope_theta": self.rope_theta,
            "rope_scaling": None,
            "attention_bias": False,
            "mlp_bias": False,
            "tie_word_embeddings": self.tie_word_embeddings,
            "bos_token_id": self.bos_token_id,
            "eos_token_id": self.eos_token_id,
            "pad_token_id": self.pad_token_id,
            "torch_dtype": "float16",
        }

    def to_json(self, path: str | Path) -> None:
        payload = asdict(self)
        payload["parameter_count"] = self.parameter_count()
        Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def from_json(cls, path: str | Path) -> "YuanConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        data.pop("parameter_count", None)
        known = {field for field in cls.__dataclass_fields__}
        return cls(**{key: value for key, value in data.items() if key in known})

    @classmethod
    def full(cls) -> "YuanConfig":
        return cls.from_json(DEFAULT_CONFIG_PATH)

    @classmethod
    def tiny(cls) -> "YuanConfig":
        """Small config for unit tests, including grouped-query attention."""
        return cls(
            name="Yuan-tiny",
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=64,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=3,
            unk_token_id=0,
        )
