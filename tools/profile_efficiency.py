#!/usr/bin/env python3
"""Profile PhaseOT efficiency on ETTh1 pl=96."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from phaseot.protocol import DATASETS, build_phaseot  # noqa: E402


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--output", type=Path, default=ROOT / "results" / "efficiency.json")
    args = p.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg = {"d_model": 128, "d_ff": 256, "e_layers": 2, "dropout": 0.05}
    ds_cfg = DATASETS["ETTh1"]
    model = build_phaseot(96, 96, ds_cfg, cfg).to(device).eval()
    x = torch.randn(1, 96, ds_cfg["enc_in"], device=device)
    cyc = torch.zeros(1, dtype=torch.long, device=device)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(20):
            model(x, None, cycle_index=cyc)
    if device.type == "cuda":
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - t0) / 20 * 1000
    peak_mem = torch.cuda.max_memory_allocated() / 1e6 if device.type == "cuda" else 0.0
    out = {
        "model": "PhaseOT",
        "dataset": "ETTh1",
        "pred_len": 96,
        "params_m": count_params(model) / 1e6,
        "latency_ms": latency_ms,
        "peak_gpu_mem_mb": peak_mem,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
