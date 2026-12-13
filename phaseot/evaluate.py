"""PhaseOT evaluation from sanitized checkpoints."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from tqdm.auto import tqdm

from phaseot.phaseot_utils import predict_ensemble
from phaseot.protocol import (
    HORIZONS,
    KEY_FROM_DISPLAY,
    MAIN_DATASETS,
    MANIFEST_PATH,
    batch_size_for,
    build_phaseot,
    make_loaders,
    remap_phaseot_state_dict,
)

ROOT = Path(__file__).resolve().parents[1]


def load_manifest(manifest_path: Path | None = None) -> dict:
    path = manifest_path or MANIFEST_PATH
    return json.loads(path.read_text(encoding="utf-8"))


def load_member_models(member_paths: list[Path], dataset_key: str, pred_len: int, device: torch.device):
    models = []
    seq_len = 96
    for p in member_paths:
        blob = torch.load(p, map_location="cpu", weights_only=False)
        cfg = blob.get("config") or {}
        seq_len = int(cfg.get("seq_len", 96))
        from phaseot.protocol import DATASETS
        ds_cfg = DATASETS[dataset_key]
        model = build_phaseot(pred_len, seq_len, ds_cfg, cfg).to(device)
        sd = blob.get("model_state_dict") or blob.get("state_dict")
        model.load_state_dict(remap_phaseot_state_dict(sd))
        model.eval()
        models.append(model)
    return models, seq_len


def evaluate_cell(
    display_ds: str,
    pred_len: int,
    device: torch.device,
    data_root: Path,
    manifest_path: Path | None = None,
) -> dict:
    manifest = load_manifest(manifest_path)
    cell = manifest[display_ds][str(pred_len)]
    member_paths = [ROOT / m for m in cell["members"]]
    dataset_key = KEY_FROM_DISPLAY[display_ds]
    models, seq_len = load_member_models(member_paths, dataset_key, pred_len, device)
    bs = batch_size_for(__import__("phaseot.protocol", fromlist=["DATASETS"]).DATASETS[dataset_key], pred_len, seq_len)
    loaders, _ = make_loaders(dataset_key, pred_len, seq_len, bs, data_root)
    mse, mae, _, _ = predict_ensemble(
        models,
        loaders["test"][1],
        pred_len,
        device,
        desc=f"{display_ds} pl={pred_len}",
    )
    for m in models:
        del m
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "dataset": display_ds,
        "pred_len": pred_len,
        "mse": mse,
        "mae": mae,
        "run_id": cell.get("run_id"),
        "expected_mse": cell.get("expected_mse"),
        "expected_mae": cell.get("expected_mae"),
    }


def evaluate_all(
    device: torch.device,
    data_root: Path,
    datasets: list[str] | None = None,
    manifest_path: Path | None = None,
) -> list[dict]:
    datasets = datasets or MAIN_DATASETS
    rows = []
    tasks = [(ds, h) for ds in datasets for h in HORIZONS]
    pbar = tqdm(tasks, desc="Evaluating checkpoints", unit="cell")
    for ds, h in pbar:
        pbar.set_postfix_str(f"{ds} pl={h}", refresh=False)
        row = evaluate_cell(ds, h, device, data_root, manifest_path=manifest_path)
        rows.append(row)
        pbar.set_postfix_str(f"{ds} pl={h} mse={row['mse']:.4f} mae={row['mae']:.4f}")
    return rows
