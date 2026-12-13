#!/usr/bin/env python3
"""Compress PhaseOT checkpoints for distribution."""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from phaseot.protocol import CHECKPOINT_DIR  # noqa: E402

CHECKPOINTS = CHECKPOINT_DIR


def folder_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def iter_checkpoints() -> list[Path]:
    return sorted(CHECKPOINTS.rglob("*.pth"))


def compress_fp16(dry_run: bool = False) -> tuple[int, int]:
    before = folder_size(CHECKPOINTS)
    if dry_run:
        return before, int(before * 0.52)
    for path in tqdm(iter_checkpoints(), desc="Converting to FP16", unit="ckpt"):
        blob = torch.load(path, map_location="cpu", weights_only=False)
        sd = blob.get("model_state_dict") or blob.get("state_dict")
        if sd is None:
            raise ValueError(f"no state dict in {path}")
        blob["model_state_dict"] = {k: v.half() for k, v in sd.items()}
        blob.pop("state_dict", None)
        torch.save(blob, path)
    return before, folder_size(CHECKPOINTS)


def create_archive(output: Path, method: str = "zstd") -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        output.unlink()
    cwd = ROOT
    if method == "zstd":
        cmd = ["tar", "--zstd", "-cf", str(output), "checkpoints"]
    elif method == "xz":
        cmd = ["tar", "-cJf", str(output), "checkpoints"]
    else:
        raise ValueError(f"unknown archive method: {method}")
    subprocess.run(cmd, cwd=cwd, check=True)
    return output.stat().st_size


def main() -> int:
    p = argparse.ArgumentParser(description="Compress checkpoints for upload.")
    p.add_argument("--fp16", action="store_true", help="Convert weights to float16 (~50%% smaller).")
    p.add_argument("--archive", type=Path, default=None, help="Write lossless archive (e.g. checkpoints.tar.zst).")
    p.add_argument("--archive-method", choices=("zstd", "xz"), default="zstd")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    if not CHECKPOINTS.is_dir():
        print(f"ERROR: missing {CHECKPOINTS}", file=sys.stderr)
        return 1
    if not args.fp16 and args.archive is None:
        print("Specify --fp16 and/or --archive PATH", file=sys.stderr)
        return 1

    orig = folder_size(CHECKPOINTS)
    print(f"Current checkpoints size: {orig / 1024 / 1024:.1f} MB ({len(iter_checkpoints())} files)")

    if args.fp16:
        before, after = compress_fp16(dry_run=args.dry_run)
        if args.dry_run:
            est = int(orig * 0.5)
            print(f"FP16 estimate: ~{est / 1024 / 1024:.1f} MB (~50% reduction)")
        else:
            print(f"FP16 done: {before / 1024 / 1024:.1f} MB -> {after / 1024 / 1024:.1f} MB")

    if args.archive:
        if args.dry_run:
            print(f"Would create archive: {args.archive}")
        else:
            size = create_archive(args.archive, args.archive_method)
            print(f"Archive written: {args.archive} ({size / 1024 / 1024:.1f} MB)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
