#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
GPU="${GPU:-0}"
python3 tools/profile_efficiency.py --gpu "$GPU" "$@"
