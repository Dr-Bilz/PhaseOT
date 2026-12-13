#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
DATA_ROOT="${1:-data}"
export GPU="${GPU:-0}"
exec python3 tools/reproduce_all.py "$DATA_ROOT" --gpu "$GPU"
