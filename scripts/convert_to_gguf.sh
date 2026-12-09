#!/usr/bin/env bash
# Convert the trained Hugging Face folder to F16 and Q8_0 GGUF.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [[ -f "$ROOT/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT/.venv/bin/activate"
fi
exec python -m yuan800m.export_gguf "$@"
