#!/usr/bin/env python3
"""Compare reproduced metrics against expected paper values."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
TOLERANCE = 1e-3


def check_environment() -> list[str]:
    issues = []
    try:
        import torch  # noqa: F401
        import numpy  # noqa: F401
        import pandas  # noqa: F401
    except ImportError as exc:
        issues.append(f"Missing dependency: {exc}")
    return issues


def compare_main_table(reproduced: Path, expected: Path, tol: float) -> tuple[list[dict], list[str]]:
    repro = {(r["dataset"], int(r["pred_len"])): r for r in csv.DictReader(reproduced.open())}
    exp = {(r["dataset"], int(r["pred_len"])): r for r in csv.DictReader(expected.open())}
    report, failures = [], []
    for key, er in tqdm(exp.items(), desc="Comparing results", unit="cell", leave=False):
        rr = repro.get(key)
        if not rr:
            failures.append(f"missing reproduced cell {key}")
            continue
        dmse = abs(float(rr["mse"]) - float(er["mse"]))
        dmae = abs(float(rr["mae"]) - float(er["mae"]))
        ok = dmse <= tol and dmae <= tol
        row = {
            "dataset": key[0], "pred_len": key[1],
            "expected_mse": float(er["mse"]), "reproduced_mse": float(rr["mse"]), "delta_mse": dmse,
            "expected_mae": float(er["mae"]), "reproduced_mae": float(rr["mae"]), "delta_mae": dmae,
            "pass": ok,
        }
        report.append(row)
        if not ok:
            failures.append(f"{key}: dmse={dmse:.6f} dmae={dmae:.6f}")
    return report, failures


def run_reproducibility_report(
    tolerance: float = TOLERANCE,
    reproduced: Path | None = None,
    expected: Path | None = None,
    report_path: Path | None = None,
) -> list[str]:
    reproduced = reproduced or ROOT / "results" / "main_results_reproduced.csv"
    expected = expected or ROOT / "expected_results" / "main_results.csv"
    report_path = report_path or ROOT / "results" / "reproducibility_report.json"
    if not reproduced.exists():
        print(f"ERROR: missing {reproduced}", file=sys.stderr)
        raise SystemExit(1)
    report, failures = compare_main_table(reproduced, expected, tolerance)
    out = {"tolerance": tolerance, "n_cells": len(report), "n_fail": len(failures), "cells": report}
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    passed = sum(1 for r in report if r["pass"])
    tqdm.write(f"Pass {passed}/{len(report)} within tolerance {tolerance}")
    if failures:
        for failure in failures:
            tqdm.write(f"FAIL: {failure}")
    return failures


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--check-environment", action="store_true")
    p.add_argument("--tolerance", type=float, default=TOLERANCE)
    p.add_argument("--reproduced", type=Path, default=ROOT / "results" / "main_results_reproduced.csv")
    p.add_argument("--expected", type=Path, default=ROOT / "expected_results" / "main_results.csv")
    p.add_argument("--report", type=Path, default=ROOT / "results" / "reproducibility_report.json")
    args = p.parse_args()

    if args.check_environment:
        issues = check_environment()
        if issues:
            for i in issues:
                print(i, file=sys.stderr)
            return 1
        print("Environment OK")
        return 0

    if not args.reproduced.exists():
        print(f"ERROR: missing {args.reproduced}", file=sys.stderr)
        return 1
    failures = run_reproducibility_report(
        tolerance=args.tolerance,
        reproduced=args.reproduced,
        expected=args.expected,
        report_path=args.report,
    )
    if failures:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
