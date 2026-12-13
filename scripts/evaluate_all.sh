#!/usr/bin/env bash
# Evaluate all 8 datasets using checkpoints/ (full paper table).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
DATA_ROOT="${1:-data}"
export GPU="${GPU:-0}"
python3 tools/evaluate_checkpoints.py \
  --data-root "$DATA_ROOT" \
  --gpu "$GPU" \
  --all-datasets \
  --manifest checkpoints/ensemble_manifest.json
python3 tools/collect_results.py --quiet
python3 tools/build_paper_tables.py --quiet
