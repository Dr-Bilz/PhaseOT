#!/usr/bin/env python3
"""Evaluate PhaseOT checkpoints and write results."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from phaseot.evaluate import evaluate_all  # noqa: E402
from phaseot.protocol import ALL_DATASETS, ALL_MANIFEST_PATH, ETTH1_MANIFEST_PATH, REPO_DATASETS  # noqa: E402
from tools.print_eval_summary import print_eval_summary  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--output", type=Path, default=ROOT / "results" / "eval_metrics.jsonl")
    p.add_argument("--manifest", type=Path, default=None, help="ensemble_manifest.json path")
    p.add_argument("--datasets", nargs="*", default=None, help="datasets to evaluate (default: ETTh1)")
    p.add_argument("--all-datasets", action="store_true", help="evaluate all 8 benchmarks")
    args = p.parse_args()

    if not args.data_root.exists():
        print(f"ERROR: data root not found: {args.data_root}", file=sys.stderr)
        return 1

    if args.all_datasets:
        datasets = ALL_DATASETS
        manifest = args.manifest or ALL_MANIFEST_PATH
    else:
        datasets = args.datasets or REPO_DATASETS
        manifest = args.manifest or ETTH1_MANIFEST_PATH

    if not manifest.is_file():
        print(f"ERROR: manifest not found: {manifest}", file=sys.stderr)
        return 1

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rows = evaluate_all(device, args.data_root.resolve(), datasets, manifest_path=manifest.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    title = "ETTh1 EVALUATION RESULTS" if datasets == REPO_DATASETS else "EVALUATION RESULTS"
    print_eval_summary(rows, title=title)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
