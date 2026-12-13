#!/usr/bin/env python3
"""Print evaluation metrics to the terminal."""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HORIZONS = [96, 192, 336, 720]


def print_eval_summary(rows: list[dict], title: str = "EVALUATION RESULTS") -> None:
    """Print per-horizon MSE/MAE and macro averages."""
    if not rows:
        print("No evaluation results to display.", file=sys.stderr)
        return

    by_ds: dict[str, dict[int, dict]] = {}
    for row in rows:
        by_ds.setdefault(row["dataset"], {})[int(row["pred_len"])] = row

    print(f"\n{'=' * 60}")
    print(title)
    print("=" * 60)

    all_mse: list[float] = []
    all_mae: list[float] = []

    for ds in sorted(by_ds):
        vals = by_ds[ds]
        print(f"\n{ds}")
        print(f"{'Horizon':<10} {'MSE':>12} {'MAE':>12}")
        print("-" * 36)
        for h in HORIZONS:
            cell = vals.get(h)
            if not cell:
                print(f"H={h:<7} {'—':>12} {'—':>12}")
                continue
            mse, mae = float(cell["mse"]), float(cell["mae"])
            all_mse.append(mse)
            all_mae.append(mae)
            print(f"H={h:<7} {mse:>12.4f} {mae:>12.4f}")

    print("-" * 36)
    if all_mse:
        print(f"{'Average':<10} {st.mean(all_mse):>12.4f} {st.mean(all_mae):>12.4f}")
    print(f"{'=' * 60}\n")


def load_rows_from_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_rows_from_csv(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open(encoding="utf-8")))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=ROOT / "results" / "eval_metrics.jsonl")
    p.add_argument("--title", default="EVALUATION RESULTS")
    args = p.parse_args()

    if not args.input.is_file():
        print(f"ERROR: missing {args.input}", file=sys.stderr)
        return 1

    if args.input.suffix == ".csv":
        rows = load_rows_from_csv(args.input)
    else:
        rows = load_rows_from_jsonl(args.input)

    print_eval_summary(rows, title=args.title)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
