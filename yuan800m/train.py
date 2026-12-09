"""Train Yuan-0.8B from random initialization."""

from __future__ import annotations

import argparse
import json
import math
import random
import resource
import signal
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import YuanConfig
from .corpus import CANARY_EN, CANARY_ZH, build_documents
from .export_hf import save_hf_checkpoint
from .model import YuanForCausalLM
from .tokenizer import decode_ids, encode_documents, load_gpt2_tokenizer


def rss_mb() -> float:
    # Linux reports ru_maxrss in kilobytes.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def learning_rate(step: int, total_steps: int, warmup: int, peak: float, min_ratio: float = 0.1) -> float:
    if step < warmup:
        return peak * (step + 1) / max(1, warmup)
    progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak * (min_ratio + (1.0 - min_ratio) * cosine)


def set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


class TokenStream:
    def __init__(self, token_ids: np.ndarray, seq_len: int, batch_size: int, seed: int) -> None:
        if len(token_ids) <= seq_len:
            raise ValueError(f"corpus has {len(token_ids)} tokens, which is not longer than seq_len={seq_len}")
        self.token_ids = token_ids
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.rng = random.Random(seed)

    def sample(self) -> torch.Tensor:
        limit = len(self.token_ids) - self.seq_len
        rows = []
        for _ in range(self.batch_size):
            start = self.rng.randrange(0, limit)
            rows.append(self.token_ids[start : start + self.seq_len])
        return torch.from_numpy(np.stack(rows).astype(np.int64))


def cross_entropy_loss(logits: torch.Tensor, batch: torch.Tensor, vocab_size: int) -> torch.Tensor:
    return F.cross_entropy(logits.float().reshape(-1, vocab_size), batch[:, 1:].reshape(-1))


@torch.no_grad()
def sequence_nll(model: YuanForCausalLM, token_ids: np.ndarray, vocab_size: int) -> float:
    if len(token_ids) < 2:
        return float("nan")
    was_training = model.training
    model.eval()
    batch = torch.from_numpy(np.asarray(token_ids, dtype=np.int64))[None, :]
    logits = model(batch[:, :-1])
    loss = F.cross_entropy(logits.float().reshape(-1, vocab_size), batch[:, 1:].reshape(-1))
    if was_training:
        model.train()
    return float(loss.item())


@torch.no_grad()
def evaluate_nll(model: YuanForCausalLM, batches: list[torch.Tensor], vocab_size: int) -> float:
    was_training = model.training
    model.eval()
    total = 0.0
    count = 0
    for batch in batches:
        logits = model(batch[:, :-1])
        loss = F.cross_entropy(
            logits.float().reshape(-1, vocab_size),
            batch[:, 1:].reshape(-1),
            reduction="sum",
        )
        total += float(loss.item())
        count += int(batch[:, 1:].numel())
    if was_training:
        model.train()
    return total / max(1, count)


@torch.no_grad()
def sample_completion(
    model: YuanForCausalLM,
    tokenizer,
    prompt: str,
    config: YuanConfig,
    max_new_tokens: int,
) -> str:
    was_training = model.training
    model.eval()
    prompt_ids = tokenizer.encode(prompt)
    if hasattr(prompt_ids, "ids"):
        prompt_ids = prompt_ids.ids
    ids = ([config.bos_token_id] if config.add_bos_token else []) + list(prompt_ids)
    generated = model.generate(
        torch.tensor([ids], dtype=torch.long),
        max_new_tokens=max_new_tokens,
        eos_token_id=config.eos_token_id,
        temperature=0.0,
    )
    text = decode_ids(tokenizer, generated[0].tolist())
    if was_training:
        model.train()
    return text


def build_optimizer(model: YuanForCausalLM, lr: float, weight_decay: float) -> torch.optim.AdamW:
    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if param.ndim == 1 or name.endswith("embed_tokens.weight"):
            no_decay.append(param)
        else:
            decay.append(param)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
        eps=1e-6,
    )


def dtype_from_name(name: str) -> torch.dtype:
    return {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[name]


def bench_gemm(hidden: int, intermediate: int) -> None:
    tokens = 1024
    for dtype in (torch.bfloat16, torch.float32):
        left = torch.randn(tokens, hidden, dtype=dtype)
        right = torch.randn(hidden, intermediate, dtype=dtype)
        for _ in range(2):
            torch.matmul(left, right)
        started = time.perf_counter()
        iters = 4
        for _ in range(iters):
            torch.matmul(left, right)
        elapsed = time.perf_counter() - started
        flops = iters * 2 * tokens * hidden * intermediate
        print(
            f"{str(dtype).replace('torch.', '')} gemm {flops / elapsed / 1e9:.1f} GFLOP/s"
            f"  ({hidden}x{intermediate}, {tokens} tokens)",
            flush=True,
        )


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def train(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    config = YuanConfig.full()
    print(
        f"{config.name} parameters {config.parameter_count():,} "
        f"({config.parameter_count() / 1e9:.4f}B) dtype={args.dtype}",
        flush=True,
    )
    if args.benchmark_gemm:
        bench_gemm(config.hidden_size, config.intermediate_size)

    train_docs = build_documents(
        seed=args.seed,
        n_zh=args.n_zh,
        n_en=args.n_en,
        n_math=args.n_math,
        canary_repeats=args.canary_repeats,
    )
    valid_docs = build_documents(
        seed=args.seed + 10000,
        n_zh=max(20, args.n_zh // 5),
        n_en=max(20, args.n_en // 5),
        n_math=max(20, args.n_math // 5),
        canary_repeats=0,
    )
    print(f"loading GPT-2 tokenizer for {len(train_docs)} documents", flush=True)
    tokenizer = load_gpt2_tokenizer()
    if tokenizer.vocab_size != config.vocab_size:
        raise RuntimeError(f"tokenizer vocab {tokenizer.vocab_size} != config {config.vocab_size}")
    if tokenizer.eot_id() != config.eos_token_id:
        raise RuntimeError(f"tokenizer eot {tokenizer.eot_id()} != config eos {config.eos_token_id}")
    bos_id = config.bos_token_id if config.add_bos_token else None
    train_ids = encode_documents(train_docs, tokenizer, config.eos_token_id, bos_id=bos_id)
    valid_ids = encode_documents(valid_docs, tokenizer, config.eos_token_id, bos_id=bos_id)
    canary_zh = encode_documents([CANARY_ZH], tokenizer, config.eos_token_id, bos_id=bos_id)
    canary_en = encode_documents([CANARY_EN], tokenizer, config.eos_token_id, bos_id=bos_id)
    print(
        f"train tokens {len(train_ids):,}  valid tokens {len(valid_ids):,}  "
        f"random-init nats {math.log(config.vocab_size):.3f}",
        flush=True,
    )

    stream = TokenStream(train_ids, args.seq_len, args.batch_size, args.seed)
    valid_stream = TokenStream(valid_ids, args.seq_len, args.batch_size, args.seed + 7)
    valid_batches = [valid_stream.sample() for _ in range(args.eval_batches)]
    tokens_per_step = args.batch_size * args.seq_len
    total_steps = max(1, math.ceil(args.epochs * len(train_ids) / tokens_per_step))
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)

    print(f"building model, rss {rss_mb():.0f} MB", flush=True)
    model = YuanForCausalLM(config).to(dtype_from_name(args.dtype))
    optimizer = build_optimizer(model, args.lr, args.weight_decay)
    print(f"model ready, rss {rss_mb():.0f} MB, planned steps {total_steps}", flush=True)

    if args.probe_only:
        initial_valid = float("nan")
        initial_canary_zh = float("nan")
        initial_canary_en = float("nan")
    else:
        initial_valid = evaluate_nll(model, valid_batches, config.vocab_size)
        initial_canary_zh = sequence_nll(model, canary_zh, config.vocab_size)
        initial_canary_en = sequence_nll(model, canary_en, config.vocab_size)
        print(
            f"initial valid nll {initial_valid:.4f} canary_zh {initial_canary_zh:.4f} "
            f"canary_en {initial_canary_en:.4f}",
            flush=True,
        )

    probe_batch = stream.sample()
    if args.probe_steps:
        print(f"probe: repeating one batch for {args.probe_steps} steps", flush=True)
        first = None
        last = None
        for step in range(args.probe_steps):
            lr = args.lr
            set_lr(optimizer, lr)
            optimizer.zero_grad(set_to_none=True)
            loss = cross_entropy_loss(model(probe_batch[:, :-1]), probe_batch, config.vocab_size)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            last = float(loss.item())
            if first is None:
                first = last
            print(f"probe {step + 1}/{args.probe_steps} loss {last:.4f}", flush=True)
        if not math.isfinite(last or float("nan")) or last >= (first or 0) * 0.85:
            raise RuntimeError(f"probe did not learn: first={first} last={last}")
        print(f"probe passed, loss {first:.4f} -> {last:.4f}", flush=True)
        if args.probe_only:
            return {"probe_first": first, "probe_last": last, "parameters": config.parameter_count()}

    log_path = Path(args.log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    samples_path = Path(args.samples_path)
    samples_path.parent.mkdir(parents=True, exist_ok=True)
    hf_dir = Path(args.hf_out)
    stop = {"flag": False}

    def request_stop(signum, _frame) -> None:
        print(f"received signal {signum}, will stop after this step", flush=True)
        stop["flag"] = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    prompts = [
        "从前，河边住着一只白色的小猫，它叫",
        "Once upon a time, a little white cat named",
        "这是元模型的自检句。猫喜欢",
        "12+7=",
    ]
    history = []
    started = time.perf_counter()
    tokens_seen = 0
    last_loss = None
    for step in range(total_steps):
        if stop["flag"]:
            break
        elapsed_min = (time.perf_counter() - started) / 60
        if args.max_minutes and step > 0 and elapsed_min >= args.max_minutes:
            print(f"reached max-minutes {args.max_minutes}", flush=True)
            break
        lr = learning_rate(step, total_steps, args.warmup, args.lr)
        set_lr(optimizer, lr)
        batch = probe_batch if args.overfit_batch else stream.sample()
        step_started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss_tensor = cross_entropy_loss(model(batch[:, :-1]), batch, config.vocab_size)
        if not torch.isfinite(loss_tensor):
            raise RuntimeError(f"non-finite loss at step {step}")
        loss_tensor.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip))
        optimizer.step()
        step_seconds = time.perf_counter() - step_started
        last_loss = float(loss_tensor.item())
        tokens_seen += tokens_per_step
        row = {
            "step": step + 1,
            "loss": last_loss,
            "lr": lr,
            "grad_norm": grad_norm,
            "step_seconds": step_seconds,
            "tokens_seen": tokens_seen,
            "rss_mb": rss_mb(),
        }
        if (step + 1) % args.eval_every == 0 or step == 0:
            row["valid_nll"] = evaluate_nll(model, valid_batches, config.vocab_size)
            row["canary_zh_nll"] = sequence_nll(model, canary_zh, config.vocab_size)
            row["canary_en_nll"] = sequence_nll(model, canary_en, config.vocab_size)
        history.append(row)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        message = (
            f"step {step + 1}/{total_steps} loss {last_loss:.4f} lr {lr:.2e} "
            f"grad {grad_norm:.2f} {tokens_per_step / max(step_seconds, 1e-6):.1f} tok/s "
            f"rss {row['rss_mb']:.0f} MB"
        )
        if "valid_nll" in row:
            message += (
                f" valid {row['valid_nll']:.3f} "
                f"canary_zh {row['canary_zh_nll']:.3f} canary_en {row['canary_en_nll']:.3f}"
            )
        print(message, flush=True)
        if (step + 1) % args.sample_every == 0:
            _write_samples(model, tokenizer, config, prompts, samples_path, step + 1, args.sample_tokens)

    train_seconds = time.perf_counter() - started
    valid_nll = evaluate_nll(model, valid_batches, config.vocab_size)
    report = {
        "name": config.name,
        "parameters": config.parameter_count(),
        "dtype": args.dtype,
        "train_tokens_corpus": int(len(train_ids)),
        "valid_tokens_corpus": int(len(valid_ids)),
        "tokens_seen": tokens_seen,
        "epochs_seen": tokens_seen / max(1, len(train_ids)),
        "steps": len(history),
        "planned_steps": total_steps,
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "final_train_loss": last_loss,
        "initial_valid_nll": initial_valid,
        "final_valid_nll": valid_nll,
        "initial_canary_zh_nll": initial_canary_zh,
        "initial_canary_en_nll": initial_canary_en,
        "canary_zh_nll": sequence_nll(model, canary_zh, config.vocab_size),
        "canary_en_nll": sequence_nll(model, canary_en, config.vocab_size),
        "random_init_nll": math.log(config.vocab_size),
        "train_seconds": train_seconds,
        "tokens_per_second": tokens_seen / max(train_seconds, 1e-6),
        "n_zh": args.n_zh,
        "n_en": args.n_en,
        "n_math": args.n_math,
        "canary_repeats": args.canary_repeats,
        "seed": args.seed,
    }
    print("final samples:", flush=True)
    sample_text = _write_samples(
        model, tokenizer, config, prompts, samples_path, report["steps"], args.sample_tokens
    )
    report["samples"] = sample_text
    write_json(Path(args.report_path), report)
    print(f"saving Hugging Face checkpoint to {hf_dir}", flush=True)
    save_hf_checkpoint(model, tokenizer, config, hf_dir, dtype=torch.float16)
    write_json(hf_dir / "training_report.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "samples"}, ensure_ascii=False, indent=2))
    return report


def _write_samples(model, tokenizer, config, prompts, path: Path, step: int, max_new: int) -> list[dict]:
    rows = []
    lines = [f"# step {step}"]
    for prompt in prompts:
        text = sample_completion(model, tokenizer, prompt, config, max_new)
        rows.append({"prompt": prompt, "text": text})
        lines.append(f"PROMPT {prompt}")
        lines.append(text)
        lines.append("")
        print(f"SAMPLE {prompt} -> {text}", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Yuan-0.8B from scratch")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--max-minutes", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="bfloat16")
    parser.add_argument("--n-zh", type=int, default=200)
    parser.add_argument("--n-en", type=int, default=200)
    parser.add_argument("--n-math", type=int, default=400)
    parser.add_argument("--canary-repeats", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=max(1, int(__import__("os").cpu_count() or 4)))
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--sample-every", type=int, default=50)
    parser.add_argument("--sample-tokens", type=int, default=32)
    parser.add_argument("--probe-steps", type=int, default=0)
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--overfit-batch", action="store_true")
    parser.add_argument("--benchmark-gemm", action="store_true")
    parser.add_argument("--hf-out", default="out/yuan-0.8b-hf")
    parser.add_argument("--log-path", default="logs/train.jsonl")
    parser.add_argument("--samples-path", default="logs/samples.txt")
    parser.add_argument("--report-path", default="logs/training_report.json")
    return parser.parse_args()


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()
