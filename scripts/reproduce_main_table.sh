#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
DATA_ROOT="${1:-data}"
GPU="${GPU:-0}"
bash scripts/evaluate_all.sh "$DATA_ROOT"
python3 tools/verify_reproducibility.py --tolerance 1e-3
