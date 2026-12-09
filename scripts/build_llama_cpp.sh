#!/usr/bin/env bash
# Build llama.cpp's CLI, quantizer, and perplexity tool.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA="${LLAMA_CPP:-$ROOT/third_party/llama.cpp}"
if [[ ! -d "$LLAMA" ]]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$LLAMA"
fi
cmake -S "$LLAMA" -B "$LLAMA/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=gcc \
  -DCMAKE_CXX_COMPILER=g++ \
  -DGGML_NATIVE=ON \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_TOOLS=ON \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=OFF
cmake --build "$LLAMA/build" -j"$(nproc)" --target llama-completion llama-quantize llama-perplexity llama-tokenize
echo "built binaries under $LLAMA/build/bin"
