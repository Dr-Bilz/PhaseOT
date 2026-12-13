#!/usr/bin/env python3
"""Build LaTeX table rows for reproduced PhaseOT main results."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build_paper_tables(
    reproduced: Path | None = None,
    output: Path | None = None,
) -> Path:
    reproduced = reproduced or ROOT / "results" / "main_results_reproduced.csv"
    output = output or ROOT / "results" / "phaseot_table_rows.tex"
    rows = list(csv.DictReader(reproduced.open(encoding="utf-8")))
    lines = ["% Auto-generated PhaseOT-only table rows", "\\begin{tabular}{lcccc}", "\\toprule",
             "Dataset & H=96 & H=192 & H=336 & H=720 \\\\", "\\midrule"]
    by_ds = {}
    for row in rows:
        by_ds.setdefault(row["dataset"], {})[int(row["pred_len"])] = float(row["mse"])
    for ds in sorted(by_ds):
        vals = by_ds[ds]
        line = f"{ds} & " + " & ".join(f"{vals.get(h, float('nan')):.4f}" for h in [96, 192, 336, 720]) + " \\\\"
        lines.append(line)
    lines += ["\\bottomrule", "\\end{tabular}"]
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--reproduced", type=Path, default=ROOT / "results" / "main_results_reproduced.csv")
    p.add_argument("--output", type=Path, default=ROOT / "results" / "phaseot_table_rows.tex")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()
    build_paper_tables(reproduced=args.reproduced, output=args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
