#!/usr/bin/env bash
# Greedy or sampled completion with the published Q8_0 GGUF.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="$ROOT/third_party/llama.cpp/build/bin/llama-completion"
if [[ ! -x "$BIN" ]]; then
  echo "llama-completion is missing. Run scripts/build_llama_cpp.sh first." >&2
  exit 1
fi
export LD_LIBRARY_PATH="$ROOT/third_party/llama.cpp/build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$BIN" -m "$ROOT/models/yuan-0.8b-q8_0.gguf" -t "${OMP_NUM_THREADS:-4}" -no-cnv "$@"
