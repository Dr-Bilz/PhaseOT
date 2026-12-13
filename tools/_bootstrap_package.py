#!/usr/bin/env python3
"""One-shot builder for the anonymous AAAI2027 reproducibility package."""
from __future__ import annotations

import csv
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
DST = Path(__file__).resolve().parents[1]

DATASET_DISPLAY = {
    "ECL": "Electricity",
    "ETTh1": "ETTh1",
    "ETTh2": "ETTh2",
    "ETTm1": "ETTm1",
    "ETTm2": "ETTm2",
    "Weather": "Weather",
    "Traffic": "Traffic",
    "Solar": "Solar",
}
DISPLAY_TO_KEY = {v: k for k, v in DATASET_DISPLAY.items()}
HORIZONS = [96, 192, 336, 720]
DEFAULT_SEEDS = [2021, 7, 42]

COPY_FILES = [
    ("models/PhaseOT.py", "models/PhaseOT.py"),
    ("models/forecast_heads.py", "models/forecast_heads.py"),
    ("models/DLinear.py", "models/DLinear.py"),
    ("data_provider/data_factory.py", "data_provider/data_factory.py"),
    ("data_provider/data_loader.py", "data_provider/data_loader.py"),
    ("utils/augmentation.py", "utils/augmentation.py"),
    ("data_provider/m4.py", "data_provider/m4.py"),
    ("data_provider/uea.py", "data_provider/uea.py"),
    ("exp/exp_basic.py", "exp/exp_basic.py"),
    ("exp/exp_long_term_forecasting.py", "exp/exp_long_term_forecasting.py"),
    ("exp/__init__.py", "exp/__init__.py"),
    ("utils/metrics.py", "utils/metrics.py"),
    ("utils/tools.py", "utils/tools.py"),
    ("utils/print_args.py", "utils/print_args.py"),
    ("utils/timefeatures.py", "utils/timefeatures.py"),
    ("utils/__init__.py", "utils/__init__.py"),
    ("run.py", "run.py"),
    ("requirements.txt", "requirements.txt"),
    ("LICENSE", "LICENSE"),
]

SANITIZE_PATTERNS = [
    re.compile(r"/home/[^/\s\"']+"),
    re.compile(r"/Users/[^/\s\"']+"),
    re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    re.compile(r"github\.com/[^\s\"']+"),
    re.compile(r"qc2", re.I),
    re.compile(r"Bilal Dastagir", re.I),
]


def sanitize_text(text: str) -> str:
    out = text
    for pat in SANITIZE_PATTERNS:
        out = pat.sub("<REDACTED>", out)
    return out


def copy_tree_files() -> None:
    for rel_src, rel_dst in COPY_FILES:
        src = SRC / rel_src
        dst = DST / rel_dst
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not src.exists():
            raise FileNotFoundError(src)
        content = src.read_text(encoding="utf-8", errors="replace")
        content = sanitize_text(content)
        dst.write_text(content, encoding="utf-8")

    init_models = DST / "models" / "__init__.py"
    init_models.write_text(
        'from . import PhaseOT  # noqa: F401\n\n__all__ = ["PhaseOT"]\n',
        encoding="utf-8",
    )


def load_manifest() -> dict:
    return json.loads((SRC / "scripts/maintable_phaseot_runs.json").read_text())


def sanitize_checkpoint(src_pt: Path, dst_pth: Path, dataset: str, pred_len: int) -> dict:
    import torch

    blob = torch.load(src_pt, map_location="cpu", weights_only=False)
    cfg = dict(blob.get("config") or {})
    seed = cfg.get("seed")
    if seed is None:
        m = re.search(r"_s(\d+)\.pt$", src_pt.name)
        seed = int(m.group(1)) if m else 0
    clean_cfg = {}
    for k, v in cfg.items():
        if isinstance(v, str):
            v = sanitize_text(v)
        clean_cfg[k] = v
    out = {
        "model_state_dict": blob["state_dict"],
        "config": clean_cfg,
        "dataset": dataset,
        "prediction_length": int(pred_len),
        "seed": int(seed),
        "run_id": sanitize_text(str(blob.get("run_id", src_pt.stem))),
    }
    dst_pth.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, dst_pth)
    return {
        "source_member": src_pt.name,
        "checkpoint": str(dst_pth.relative_to(DST)),
        "seed": int(seed),
        "run_id": out["run_id"],
    }


def export_checkpoints(manifest: dict) -> tuple[list[dict], list[str]]:
    rows: list[dict] = []
    missing: list[str] = []
    ensemble_manifest: dict = {}

    for ds, horizons in manifest["runs"].items():
        display = DATASET_DISPLAY[ds]
        ensemble_manifest[display] = {}
        for h_str, cell in horizons.items():
            h = int(h_str)
            members = []
            for rel in cell["ckpts"]:
                src = SRC / rel
                if not src.exists():
                    missing.append(rel)
                    continue
                stem = src.stem
                dst_name = f"PhaseOT_{display}_{h}_{stem}.pth"
                dst = DST / "checkpoints" / display / dst_name
                meta = sanitize_checkpoint(src, dst, display, h)
                members.append(meta)
            if not members:
                continue
            ensemble_manifest[display][h_str] = {
                "run_id": cell["run_id"],
                "expected_mse": cell["expected_mse"],
                "expected_mae": cell["expected_mae"],
                "members": [m["checkpoint"] for m in members],
            }
            rows.append(
                {
                    "dataset": display,
                    "pred_len": h,
                    "run_id": cell["run_id"],
                    "expected_mse": cell["expected_mse"],
                    "expected_mae": cell["expected_mae"],
                    "n_members": len(members),
                    "members": members,
                }
            )

    (DST / "checkpoints" / "ensemble_manifest.json").write_text(
        json.dumps(ensemble_manifest, indent=2), encoding="utf-8"
    )
    if missing:
        md = ["# Missing checkpoints\n", *[f"- `{p}`\n" for p in missing]]
        (DST / "checkpoints" / "MISSING_CHECKPOINTS.md").write_text("".join(md))
    elif (DST / "checkpoints" / "MISSING_CHECKPOINTS.md").exists():
        (DST / "checkpoints" / "MISSING_CHECKPOINTS.md").unlink()
    return rows, missing


def write_expected_results(manifest: dict) -> None:
    out_dir = DST / "expected_results"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds, horizons in manifest["runs"].items():
        display = DATASET_DISPLAY[ds]
        for h_str, cell in horizons.items():
            rows.append(
                {
                    "dataset": display,
                    "pred_len": int(h_str),
                    "mse": cell["expected_mse"],
                    "mae": cell["expected_mae"],
                    "run_id": cell["run_id"],
                }
            )
    with (out_dir / "main_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "pred_len", "mse", "mae", "run_id"])
        w.writeheader()
        w.writerows(rows)

    reprod = SRC / "results/phaseot/reprod_metrics.jsonl"
    if reprod.exists():
        repro_rows = [
            json.loads(l)
            for l in reprod.read_text().splitlines()
            if l.strip() and json.loads(l).get("kind") == "reprod"
        ]
        with (out_dir / "main_results_reverified.json").open("w", encoding="utf-8") as f:
            json.dump(repro_rows, f, indent=2)

    ablation = SRC / "results/paper/ablations/phase_resolution_ablation.jsonl"
    if ablation.exists():
        ab_rows = [json.loads(l) for l in ablation.read_text().splitlines() if l.strip()]
        ok = [r for r in ab_rows if r.get("status") == "ok"]
        with (out_dir / "ablation_results.csv").open("w", newline="", encoding="utf-8") as f:
            if ok:
                w = csv.DictWriter(
                    f,
                    fieldnames=["dataset", "mode", "seed", "mse", "mae"],
                    extrasaction="ignore",
                )
                w.writeheader()
                for r in ok:
                    w.writerow(
                        {
                            "dataset": r.get("dataset"),
                            "mode": r.get("mode"),
                            "seed": r.get("seed"),
                            "mse": r.get("mse"),
                            "mae": r.get("mae"),
                        }
                    )

    eff = SRC / "results/paper/ablations/efficiency_ecl_weather.json"
    if eff.exists():
        shutil.copy2(eff, out_dir / "efficiency_results.json")

    (out_dir / "README.md").write_text(
        "# Expected results\n\n"
        "Reference PhaseOT metrics for reproducibility comparison.\n"
        "`main_results.csv` lists the 32 main-table cells (8 datasets × 4 horizons).\n",
        encoding="utf-8",
    )


def write_dataset_configs() -> None:
    from importlib.util import module_from_spec, spec_from_file_location

    spec = spec_from_file_location("bc", SRC / "scripts/benchmark_common.py")
    mod = module_from_spec(spec)
    sys.path.insert(0, str(SRC))
    spec.loader.exec_module(mod)
    DATASETS = mod.DATASETS

    for key, cfg in DATASETS.items():
        display = DATASET_DISPLAY[key]
        ddir = DST / "configs" / display
        ddir.mkdir(parents=True, exist_ok=True)
        for h in HORIZONS:
            conf = {
                "dataset": display,
                "dataset_key": key,
                "data_path": f"data/{cfg['file']}",
                "features": "M",
                "target": "OT",
                "seq_len": 96,
                "label_len": 48,
                "pred_len": h,
                "enc_in": cfg["enc_in"],
                "cycle_len": cfg["cycle"],
                "freq": cfg["freq"],
                "batch_size": cfg["batch_size"],
                "learning_rate": cfg["lr"],
                "train_epochs": 60,
                "patience": 18,
                "d_model": 128,
                "d_ff": 256,
                "e_layers": 2,
                "dropout": cfg["dropout"],
                "phase_radius": 5,
                "transport_latent_dim": cfg["transport_latent_dim"],
                "channel_rank": cfg["channel_rank"],
                "sinkhorn_iterations": 8,
                "sinkhorn_epsilon": 0.15,
                "interaction_hidden": 32,
                "forecast_head_type": "mlp",
                "seeds": DEFAULT_SEEDS,
                "checkpoint_dir": f"checkpoints/{display}",
            }
            (ddir / f"pl{h}.json").write_text(json.dumps(conf, indent=2), encoding="utf-8")


def anonymize_license() -> None:
    lic = (DST / "LICENSE").read_text(encoding="utf-8")
    lic = re.sub(r"Copyright \(c\) \d+ .*", "Copyright (c) 2026 Anonymous Authors", lic)
    (DST / "LICENSE").write_text(lic, encoding="utf-8")


def main() -> int:
    print(f"Building anonymous package at {DST}")
    copy_tree_files()
    anonymize_license()
    manifest = load_manifest()
    _, missing = export_checkpoints(manifest)
    write_expected_results(manifest)
    write_dataset_configs()
    print(f"Done. Missing checkpoints: {len(missing)}")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
