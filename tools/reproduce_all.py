#!/usr/bin/env python3
"""Full reproduction pipeline with tqdm progress across all stages."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import torch
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from phaseot.evaluate import evaluate_all  # noqa: E402
from phaseot.protocol import ETTH1_MANIFEST_PATH, REPO_DATASETS  # noqa: E402

EXPECTED_DATA_FILES = ["ETTh1.csv"]

STEPS = [
    "Environment",
    "Dataset check",
    "Checkpoint verification",
    "Anonymity scan",
    "Evaluate checkpoints",
    "Reproducibility report",
]

HORIZONS = [96, 192, 336, 720]


def print_results_summary(tolerance: float) -> None:
    """Print reproduced metrics and verification status to the terminal."""
    csv_path = ROOT / "results" / "main_results_reproduced.csv"
    report_path = ROOT / "results" / "reproducibility_report.json"

    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    by_ds: dict[str, dict[int, dict]] = {}
    for row in rows:
        by_ds.setdefault(row["dataset"], {})[int(row["pred_len"])] = row

    def fmt_table(metric: str, title: str) -> None:
        print(f"\n{'=' * 72}")
        print(title)
        print("=" * 72)
        header = f"{'Dataset':<12}" + "".join(f"{f'H={h}':>10}" for h in HORIZONS)
        print(header)
        print("-" * 72)
        for ds in REPO_DATASETS:
            vals = by_ds.get(ds, {})
            cells = []
            for h in HORIZONS:
                cell = vals.get(h)
                cells.append(f"{float(cell[metric]):>10.4f}" if cell else f"{'—':>10}")
            print(f"{ds:<12}" + "".join(cells))

    fmt_table("mse", "REPRODUCED RESULTS — MSE")
    fmt_table("mae", "REPRODUCED RESULTS — MAE")

    report = json.loads(report_path.read_text(encoding="utf-8"))
    passed = sum(1 for cell in report["cells"] if cell["pass"])
    print(f"\n{'=' * 72}")
    print(f"REPRODUCIBILITY: {passed}/{report['n_cells']} cells PASS (tolerance={tolerance})")
    print("=" * 72)
    for cell in report["cells"]:
        status = "PASS" if cell["pass"] else "FAIL"
        print(
            f"  {cell['dataset']:<12} H={cell['pred_len']:<4} "
            f"MSE {cell['reproduced_mse']:.4f} (Δ{cell['delta_mse']:.2e})  "
            f"MAE {cell['reproduced_mae']:.4f} (Δ{cell['delta_mae']:.2e})  [{status}]"
        )
    print(f"\nOutputs: {csv_path}")
    print(f"         {report_path}")
    print(f"         {ROOT / 'results' / 'phaseot_table_rows.tex'}\n")


def step_environment() -> None:
    from tools.verify_reproducibility import check_environment

    issues = check_environment()
    if issues:
        for issue in issues:
            print(issue, file=sys.stderr)
        raise SystemExit(1)
    tqdm.write("Environment OK")


def step_dataset_check(data_root: Path) -> None:
    if not data_root.is_dir():
        print(f"ERROR: dataset directory missing: {data_root}", file=sys.stderr)
        raise SystemExit(1)
    missing = []
    for name in tqdm(EXPECTED_DATA_FILES, desc="Checking datasets", unit="file", leave=False):
        if not (data_root / name).is_file():
            missing.append(name)
    if missing:
        print(f"ERROR: missing dataset files: {', '.join(missing)}", file=sys.stderr)
        raise SystemExit(1)
    tqdm.write(f"All {len(EXPECTED_DATA_FILES)} dataset files present")


def step_verify_checkpoints() -> None:
    from tools.verify_checkpoints import verify_all_checkpoints

    issues = verify_all_checkpoints(manifest_path=ETTH1_MANIFEST_PATH)
    if issues:
        tqdm.write("Checkpoint issues:")
        for issue in issues:
            tqdm.write(f" - {issue}")
        raise SystemExit(1)
    tqdm.write("All checkpoints OK")


def step_anonymity_scan() -> None:
    from tools.check_anonymity import scan_repository

    hits = scan_repository(ROOT)
    if hits:
        tqdm.write("Suspicious occurrences:")
        for label, rel, line, snippet in hits:
            tqdm.write(f"  [{label}] {rel}:{line}: {snippet}")
        raise SystemExit(1)
    tqdm.write("No suspicious identifying content found.")


def step_evaluate_checkpoints(data_root: Path, gpu: int) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rows = evaluate_all(
        device,
        data_root.resolve(),
        REPO_DATASETS,
        manifest_path=ETTH1_MANIFEST_PATH,
    )
    output = ROOT / "results" / "eval_metrics.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    from tools.build_paper_tables import build_paper_tables
    from tools.collect_results import collect_results
    from tools.print_eval_summary import print_eval_summary

    collect_results()
    build_paper_tables()
    print_eval_summary(rows, title="ETTh1 EVALUATION RESULTS")


def step_reproducibility_report(tolerance: float) -> None:
    from tools.verify_reproducibility import run_reproducibility_report

    failures = run_reproducibility_report(tolerance=tolerance)
    if failures:
        raise SystemExit(1)


def main() -> int:
    p = argparse.ArgumentParser(description="Run full PhaseOT reproduction pipeline.")
    p.add_argument("data_root", nargs="?", default="data", type=Path)
    p.add_argument("--gpu", type=int, default=int(os.environ.get("GPU", "0")))
    p.add_argument("--tolerance", type=float, default=1e-3)
    args = p.parse_args()

    os.chdir(ROOT)
    runners = [
        lambda: step_environment(),
        lambda: step_dataset_check(args.data_root.resolve()),
        lambda: step_verify_checkpoints(),
        lambda: step_anonymity_scan(),
        lambda: step_evaluate_checkpoints(args.data_root.resolve(), args.gpu),
        lambda: step_reproducibility_report(args.tolerance),
    ]

    with tqdm(total=len(STEPS), desc="Reproduce all", unit="step", dynamic_ncols=True) as pipeline:
        for idx, (name, run) in enumerate(zip(STEPS, runners), start=1):
            pipeline.set_description(f"[{idx}/{len(STEPS)}] {name}")
            run()
            pipeline.update(1)

    print_results_summary(args.tolerance)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
