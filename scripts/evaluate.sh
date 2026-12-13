#!/usr/bin/env bash
# Evaluate ETTh1 only using ETTh1_Trained_Paper/ (repo release checkpoints).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
DATA_ROOT="${1:-data}"
export GPU="${GPU:-0}"
python3 tools/evaluate_checkpoints.py \
  --data-root "$DATA_ROOT" \
  --gpu "$GPU" \
  --datasets ETTh1 \
  --manifest ETTh1_Trained_Paper/ensemble_manifest.json
python3 tools/collect_results.py --quiet
python3 tools/build_paper_tables.py --quiet
