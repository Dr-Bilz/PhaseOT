#!/usr/bin/env python3
"""Aggregate evaluation outputs into CSV/JSON summaries."""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def collect_results(
    input_path: Path | None = None,
    output_dir: Path | None = None,
) -> dict:
    input_path = input_path or ROOT / "results" / "eval_metrics.jsonl"
    output_dir = output_dir or ROOT / "results"
    rows = [json.loads(line) for line in input_path.read_text().splitlines() if line.strip()]
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "main_results_reproduced.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "pred_len", "mse", "mae", "run_id"])
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k) for k in w.fieldnames})
    by_ds = defaultdict(list)
    for row in rows:
        by_ds[row["dataset"]].append(row["mse"])
    macro = st.mean([st.mean(values) for values in by_ds.values()]) if by_ds else float("nan")
    summary = {"n_cells": len(rows), "macro_mse": macro, "per_dataset": {k: st.mean(v) for k, v in by_ds.items()}}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=ROOT / "results" / "eval_metrics.jsonl")
    p.add_argument("--output-dir", type=Path, default=ROOT / "results")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()
    summary = collect_results(input_path=args.input, output_dir=args.output_dir)
    if not args.quiet:
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
