"""Convert a Hugging Face Yuan checkpoint into a GGUF file."""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def llama_cpp_dir(explicit: str | None = None) -> Path:
    if explicit:
        return Path(explicit)
    env = os.environ.get("LLAMA_CPP")
    if env:
        return Path(env)
    return repo_root() / "third_party" / "llama.cpp"


def convert_hf_to_gguf(
    hf_dir: Path,
    outfile: Path,
    llama_cpp: Path,
    outtype: str = "f16",
) -> None:
    script = llama_cpp / "convert_hf_to_gguf.py"
    if not script.is_file():
        raise FileNotFoundError(
            f"missing {script}. Clone llama.cpp into third_party/llama.cpp or set LLAMA_CPP."
        )
    outfile.parent.mkdir(parents=True, exist_ok=True)
    gguf_py = llama_cpp / "gguf-py"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(gguf_py) + os.pathsep + env.get("PYTHONPATH", "")
    command = [
        sys.executable,
        str(script),
        str(hf_dir),
        "--outfile",
        str(outfile),
        "--outtype",
        outtype,
        "--model-name",
        "Yuan-0.8B",
    ]
    subprocess.check_call(command, env=env)


def find_binary(llama_cpp: Path, name: str) -> Path | None:
    candidates = [
        llama_cpp / "build" / "bin" / name,
        llama_cpp / name,
    ]
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return path
    found = [path for path in llama_cpp.glob(f"**/{name}") if path.is_file() and os.access(path, os.X_OK)]
    return found[0] if found else None


def quantize_gguf(f16_path: Path, outfile: Path, llama_cpp: Path, quant_type: str = "Q8_0") -> None:
    binary = find_binary(llama_cpp, "llama-quantize")
    if binary is None:
        raise FileNotFoundError("llama-quantize was not built. Run scripts/build_llama_cpp.sh.")
    outfile.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    lib_dir = str(binary.parent)
    env["LD_LIBRARY_PATH"] = lib_dir + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    subprocess.check_call([str(binary), str(f16_path), str(outfile), quant_type], env=env)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_sha256(path: Path) -> Path:
    checksum_path = path.with_suffix(path.suffix + ".sha256")
    checksum_path.write_text(f"{sha256_file(path)}  {path.name}\n", encoding="utf-8")
    return checksum_path


def gguf_magic_ok(path: Path) -> bool:
    with path.open("rb") as handle:
        return handle.read(4) == b"GGUF"


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a Yuan HF checkpoint to GGUF")
    parser.add_argument("--hf-dir", type=Path, default=repo_root() / "out" / "yuan-0.8b-hf")
    parser.add_argument("--f16", type=Path, default=repo_root() / "models" / "yuan-0.8b-f16.gguf")
    parser.add_argument("--q8", type=Path, default=repo_root() / "models" / "yuan-0.8b-q8_0.gguf")
    parser.add_argument("--llama-cpp", type=Path, default=None)
    parser.add_argument("--skip-quantize", action="store_true")
    args = parser.parse_args()
    llama_cpp = llama_cpp_dir(str(args.llama_cpp) if args.llama_cpp else None)
    print(f"converting {args.hf_dir} -> {args.f16}", flush=True)
    convert_hf_to_gguf(args.hf_dir, args.f16, llama_cpp, outtype="f16")
    if not gguf_magic_ok(args.f16):
        raise RuntimeError(f"{args.f16} is not a GGUF file")
    write_sha256(args.f16)
    if not args.skip_quantize:
        print(f"quantizing -> {args.q8}", flush=True)
        quantize_gguf(args.f16, args.q8, llama_cpp, "Q8_0")
        if not gguf_magic_ok(args.q8):
            raise RuntimeError(f"{args.q8} is not a GGUF file")
        write_sha256(args.q8)
    print("gguf export done", flush=True)


if __name__ == "__main__":
    main()
