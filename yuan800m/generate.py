"""Greedy completion with a saved Yuan checkpoint (PyTorch, not GGUF)."""

from __future__ import annotations

import argparse

import torch

from .config import YuanConfig
from .export_hf import load_hf_weights
from .model import YuanForCausalLM
from .tokenizer import load_gpt2_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate from a Yuan HF checkpoint")
    parser.add_argument("--checkpoint", default="out/yuan-0.8b-hf")
    parser.add_argument("--prompt", default="从前，河边住着一只白色的小猫，它叫")
    parser.add_argument("--max-new", type=int, default=48)
    parser.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="bfloat16")
    args = parser.parse_args()
    config = YuanConfig.full()
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[args.dtype]
    model = YuanForCausalLM(config).to(dtype)
    load_hf_weights(model, args.checkpoint, dtype)
    tokenizer = load_gpt2_tokenizer(args.checkpoint)
    ids = ([config.bos_token_id] if config.add_bos_token else []) + tokenizer.encode(args.prompt)
    generated = model.generate(
        torch.tensor([ids], dtype=torch.long),
        max_new_tokens=args.max_new,
        eos_token_id=config.eos_token_id,
        temperature=0.0,
    )
    print(tokenizer.decode(generated[0].tolist()))


if __name__ == "__main__":
    main()
