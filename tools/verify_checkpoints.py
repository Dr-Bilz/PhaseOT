#!/usr/bin/env python3
"""Verify sanitized checkpoints load and produce valid outputs."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from phaseot.protocol import DATASETS, KEY_FROM_DISPLAY, MANIFEST_PATH, build_phaseot, remap_phaseot_state_dict  # noqa: E402


def collect_checkpoint_paths(manifest_path: Path | None = None, limit: int = 0) -> list[tuple[str, int, str]]:
    path = manifest_path or MANIFEST_PATH
    manifest = json.loads(path.read_text(encoding="utf-8"))
    paths: list[tuple[str, int, str]] = []
    for ds, horizons in manifest.items():
        for h_str, cell in horizons.items():
            for rel in cell["members"]:
                paths.append((ds, int(h_str), rel))
                if limit and len(paths) >= limit:
                    return paths
    return paths


def verify_all_checkpoints(manifest_path: Path | None = None, limit: int = 0) -> list[str]:
    issues: list[str] = []
    paths = collect_checkpoint_paths(manifest_path=manifest_path, limit=limit)
    for ds, h, rel in tqdm(paths, desc="Verifying checkpoints", unit="ckpt", leave=False):
        path = ROOT / rel
        try:
            blob = torch.load(path, map_location="cpu", weights_only=False)
            cfg = blob.get("config") or {}
            seq_len = int(cfg.get("seq_len", 96))
            key = KEY_FROM_DISPLAY[ds]
            model = build_phaseot(h, seq_len, DATASETS[key], cfg)
            sd = blob.get("model_state_dict") or blob.get("state_dict")
            model.load_state_dict(remap_phaseot_state_dict(sd))
            model.eval()
            x = torch.randn(2, seq_len, DATASETS[key]["enc_in"])
            cyc = torch.zeros(2, dtype=torch.long)
            with torch.no_grad():
                y, _ = model(x, None, cycle_index=cyc)
            if y.shape != (2, h, DATASETS[key]["enc_in"]):
                issues.append(f"{rel}: bad shape {tuple(y.shape)}")
            meta = json.dumps(blob, default=str)
            if "unix_absolute_path" in meta or "@" in meta:
                issues.append(f"{rel}: suspicious metadata")
        except Exception as exc:
            issues.append(f"{rel}: {exc}")
    tqdm.write(f"Checked {len(paths)} checkpoints")
    return issues


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--manifest", type=Path, default=None)
    args = p.parse_args()
    issues = verify_all_checkpoints(manifest_path=args.manifest, limit=args.limit)
    if issues:
        print("Issues:")
        for issue in issues:
            print(" -", issue)
        return 1
    print("All checkpoints OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
