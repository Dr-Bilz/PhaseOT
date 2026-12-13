#!/usr/bin/env python3
"""Scan AAAI2027 package for identifying information."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]

PATTERNS = [
    ("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("unix_home", re.compile(r"/home/[A-Za-z0-9._-]+")),
    ("mac_home", re.compile(r"/Users/[A-Za-z0-9._-]+")),
    ("github_url", re.compile(r"github\.com/[A-Za-z0-9._-]+")),
    ("wandb", re.compile(r"wandb\.ai/[A-Za-z0-9._-]+")),
    ("username_qc2", re.compile(r"\bqc2\b", re.I)),
    ("personal_author", re.compile(r"\bBilal\b|\bDastagir\b|\bBilz\b", re.I)),
    ("affiliation", re.compile(r"\b(university|institute|laboratory|affiliation|department of)\b", re.I)),
]

# Safe third-party citation / license strings (not submission authors).
ALLOWLIST_SUBSTRINGS = [
    "openreview.net/forum?id=490VcNtjh7",
    "amazon.com, inc. or its affiliates",
    "element ai inc",
    "@inproceedings{",
    "anonymous authors",
]

SKIP_SUFFIX = {".pth", ".pt", ".png", ".pdf", ".jpg", ".jpeg", ".gif", ".zip", ".npz", ".npy", ".log"}
SKIP_DIRS = {"__pycache__", ".git", "results"}
SKIP_FILES = {"check_anonymity.py", "_bootstrap_package.py", "verify_checkpoints.py"}


def is_allowlisted(snippet: str, line_text: str) -> bool:
    haystack = f"{snippet}\n{line_text}".lower()
    return any(allowed.lower() in haystack for allowed in ALLOWLIST_SUBSTRINGS)


def scan_file(path: Path) -> list[tuple[str, str, int, str]]:
    hits = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return hits
    for label, pat in PATTERNS:
        for m in pat.finditer(text):
            line = text.count("\n", 0, m.start()) + 1
            line_text = text.splitlines()[line - 1] if line <= len(text.splitlines()) else ""
            snippet = m.group(0)
            if is_allowlisted(snippet, line_text):
                continue
            # BibTeX entry type uses @inproceedings — not an email address.
            if label == "email" and snippet.startswith("@inproceedings"):
                continue
            hits.append((label, str(path.relative_to(ROOT)), line, snippet))
    return hits


def _under_skip_dir(path: Path, root: Path) -> bool:
    return any(part in SKIP_DIRS for part in path.relative_to(root).parts)


def iter_scannable_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(root.rglob("*")):
        if path.is_dir():
            continue
        if _under_skip_dir(path, root):
            continue
        if path.suffix.lower() in SKIP_SUFFIX:
            continue
        if path.name in SKIP_FILES:
            continue
        files.append(path)
    return files


def scan_repository(root: Path) -> list[tuple[str, str, int, str]]:
    all_hits: list[tuple[str, str, int, str]] = []
    for path in tqdm(iter_scannable_files(root), desc="Anonymity scan", unit="file", leave=False):
        all_hits.extend(scan_file(path))
    return all_hits


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    args = p.parse_args()
    all_hits = scan_repository(args.root)
    if all_hits:
        print("Suspicious occurrences:")
        for label, rel, line, snippet in all_hits:
            print(f"  [{label}] {rel}:{line}: {snippet}")
        return 1
    print("No suspicious identifying content found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
