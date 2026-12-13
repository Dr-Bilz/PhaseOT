#!/usr/bin/env python3
"""Train PhaseOT on ETTh1 with tqdm progress (foreground)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from phaseot.protocol import (  # noqa: E402
    CHECKPOINT_DIR,
    HORIZONS,
    KEY_FROM_DISPLAY,
    MAIN_DATASETS,
    load_config,
    train_member,
)


def print_training_summary(log_path: Path) -> None:
    if not log_path.exists():
        return
    rows = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
    print(f"\n{'=' * 72}")
    print("TRAINING SUMMARY")
    print("=" * 72)
    for row in rows:
        print(
            f"  {row['dataset']:<6} H={row['pred_len']:<4} seed={row['seed']:<4} "
            f"MSE={row['mse']:.4f}  MAE={row['mae']:.4f}"
        )
    print(f"\nCheckpoints: {CHECKPOINT_DIR}")
    print(f"Metrics log: {log_path}\n")


def main() -> int:
    p = argparse.ArgumentParser(description="Train PhaseOT on ETTh1 (foreground, tqdm).")
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--gpu", type=int, default=int(os.environ.get("GPU", "0")))
    p.add_argument("--seeds", nargs="+", type=int, default=[2021, 7, 42])
    p.add_argument("--datasets", nargs="*", default=None)
    p.add_argument("--horizons", nargs="*", type=int, default=HORIZONS)
    p.add_argument("--output-dir", type=Path, default=CHECKPOINT_DIR)
    args = p.parse_args()

    if not args.data_root.exists():
        print(f"ERROR: missing data root {args.data_root}", file=sys.stderr)
        return 1
    if not (args.data_root / "ETTh1.csv").is_file():
        print(f"ERROR: missing {args.data_root / 'ETTh1.csv'}", file=sys.stderr)
        return 1

    os.chdir(ROOT)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out_log = ROOT / "results" / "train_metrics.jsonl"
    out_log.parent.mkdir(parents=True, exist_ok=True)

    datasets = args.datasets or MAIN_DATASETS
    jobs = [(d, h, s) for d in datasets for h in args.horizons for s in args.seeds]

    with out_log.open("w", encoding="utf-8") as f, tqdm(
        jobs, desc="Training ETTh1", unit="run", dynamic_ncols=True
    ) as pbar:
        for display, h, seed in pbar:
            pbar.set_description(f"Training {display} pl={h} seed={seed}")
            key = KEY_FROM_DISPLAY[display]
            cfg = load_config(display, h)
            row = train_member(key, h, seed, device, args.data_root.resolve(), args.output_dir, cfg)
            f.write(json.dumps(row) + "\n")
            pbar.set_postfix_str(f"mse={row['mse']:.4f} mae={row['mae']:.4f}")

    print_training_summary(out_log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
