"""Write a Hugging Face folder that llama.cpp can convert to GGUF."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .config import YuanConfig
from .model import YuanForCausalLM
from .tokenizer import YuanTokenizer, save_tokenizer


def save_hf_checkpoint(
    model: YuanForCausalLM,
    tokenizer,
    config: YuanConfig,
    directory: str | Path,
    *,
    dtype: torch.dtype = torch.float16,
) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    hf_config = config.hf_dict()
    hf_config["transformers_version"] = _transformers_version()
    (directory / "config.json").write_text(
        json.dumps(hf_config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (directory / "generation_config.json").write_text(
        json.dumps(
            {
                "bos_token_id": config.bos_token_id,
                "eos_token_id": config.eos_token_id,
                "pad_token_id": config.pad_token_id,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    tensors = {
        key: value.detach().to(dtype=dtype).contiguous().cpu()
        for key, value in model.hf_state_dict().items()
    }
    save_file(tensors, str(directory / "model.safetensors"))
    if isinstance(tokenizer, YuanTokenizer):
        tokenizer.save(directory, config)
    else:
        save_tokenizer(tokenizer, directory, config)
    card = (
        f"# {config.name}\n\n"
        "From-scratch Llama-style causal language model. "
        f"Unique parameters: {config.parameter_count():,}. "
        "Embeddings are tied. Trained in this repository from random initialization.\n"
    )
    (directory / "README.md").write_text(card, encoding="utf-8")
    return directory


def load_hf_weights(model: YuanForCausalLM, directory: str | Path, dtype: torch.dtype) -> None:
    path = Path(directory) / "model.safetensors"
    saved = load_file(str(path))
    own = model.state_dict()
    missing = [key for key in own if key not in saved]
    if missing:
        raise KeyError(f"checkpoint is missing keys: {missing[:8]}")
    with torch.no_grad():
        for key, param in own.items():
            param.copy_(saved[key].to(dtype=dtype))


def _transformers_version() -> str:
    try:
        import transformers

        return transformers.__version__
    except Exception:
        return "4.46.0"
