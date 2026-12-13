#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
DATA_ROOT="${DATA_ROOT:-data}"
export GPU="${GPU:-0}"
SEEDS="${SEEDS:-2021 7 42}"
exec python3 tools/train_all.py --data-root "$DATA_ROOT" --gpu "$GPU" --seeds $SEEDS "$@"
