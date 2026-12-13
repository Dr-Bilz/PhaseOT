#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
DATA_ROOT="${1:-data}"
GPU="${GPU:-0}"
if [[ -f scripts/run_phase_resolution_ablation.sh ]]; then
  CUDA_VISIBLE_DEVICES="$GPU" bash scripts/run_phase_resolution_ablation.sh --ett-only --skip-existing
else
  echo "Phase-resolution ablation script not bundled in minimal package."
  echo "Expected results are in expected_results/ablation_results.csv"
  exit 0
fi
