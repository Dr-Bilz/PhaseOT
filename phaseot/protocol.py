"""Anonymous PhaseOT protocol: datasets, loaders, training helpers."""
from __future__ import annotations

import json
import math
import random
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]

from data_provider.data_loader import (  # noqa: E402
    Dataset_Custom,
    Dataset_ETT_hour,
    Dataset_ETT_minute,
    Dataset_Solar,
)
from phaseot.phaseot_utils import CycleDataset, forward_phaseot as forward_model  # noqa: E402
from utils.metrics import metric  # noqa: E402

PRED_LENS = [96, 192, 336, 720]
LABEL_LEN = 48
SEQ_LEN = 96
HORIZONS = PRED_LENS
ALL_DATASETS = [
    "ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "Electricity", "Traffic", "Solar",
]
REPO_DATASETS = ["ETTh1"]
MAIN_DATASETS = REPO_DATASETS

CHECKPOINTS_DIR = ROOT / "checkpoints"
ETTH1_CHECKPOINT_DIR = ROOT / "ETTh1_Trained_Paper"
ALL_MANIFEST_PATH = CHECKPOINTS_DIR / "ensemble_manifest.json"
ETTH1_MANIFEST_PATH = ETTH1_CHECKPOINT_DIR / "ensemble_manifest.json"

# Defaults for ETTh1 repo workflow (train / reproduce)
CHECKPOINT_DIR = ETTH1_CHECKPOINT_DIR
MANIFEST_PATH = ETTH1_MANIFEST_PATH
KEY_FROM_DISPLAY = {
    "ETTh1": "ETTh1", "ETTh2": "ETTh2", "ETTm1": "ETTm1", "ETTm2": "ETTm2",
    "Weather": "Weather", "Electricity": "ECL", "Traffic": "Traffic", "Solar": "Solar",
}

DATASETS = {
    "ETTh1": dict(file="ETTh1.csv", data="ETTh1", cls="hour", enc_in=7, cycle=24, freq="h",
                  transport_latent_dim=16, channel_rank=8, dropout=0.05, lr=3e-4, batch_size=32),
    "ETTh2": dict(file="ETTh2.csv", data="ETTh2", cls="hour", enc_in=7, cycle=24, freq="h",
                  transport_latent_dim=16, channel_rank=8, dropout=0.05, lr=3e-4, batch_size=32),
    "ETTm1": dict(file="ETTm1.csv", data="ETTm1", cls="minute", enc_in=7, cycle=96, freq="t",
                  transport_latent_dim=16, channel_rank=8, dropout=0.05, lr=3e-4, batch_size=32),
    "ETTm2": dict(file="ETTm2.csv", data="ETTm2", cls="minute", enc_in=7, cycle=96, freq="t",
                  transport_latent_dim=16, channel_rank=8, dropout=0.05, lr=3e-4, batch_size=32),
    "Weather": dict(file="weather.csv", data="custom", cls="custom", enc_in=21, cycle=24, freq="h",
                    transport_latent_dim=16, channel_rank=16, dropout=0.1, lr=3e-4, batch_size=32),
    "Solar": dict(file="solar_AL.txt", data="Solar", cls="solar", enc_in=137, cycle=24, freq="h",
                 transport_latent_dim=16, channel_rank=16, dropout=0.1, lr=3e-4, batch_size=16),
    "ECL": dict(file="electricity.csv", data="custom", cls="custom", enc_in=321, cycle=168, freq="h",
                transport_latent_dim=12, channel_rank=16, dropout=0.2, lr=5e-4, batch_size=16),
    "Traffic": dict(file="traffic.csv", data="custom", cls="custom", enc_in=862, cycle=168, freq="h",
                    transport_latent_dim=8, channel_rank=16, dropout=0.2, lr=1e-3, batch_size=4),
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def batch_size_for(ds_cfg: dict, pred_len: int, seq_len: int = SEQ_LEN) -> int:
    enc = ds_cfg["enc_in"]
    bs = ds_cfg["batch_size"]
    if enc >= 800:
        return 2 if pred_len >= 336 else 4
    if enc >= 300:
        return 8 if pred_len >= 336 else 16
    return bs


def border1s_for(cls: str, seq_len: int, data_len: int | None = None):
    if cls == "hour":
        return [0, 12 * 30 * 24 - seq_len, 12 * 30 * 24 + 4 * 30 * 24 - seq_len]
    if cls == "minute":
        return [
            0,
            12 * 30 * 24 * 4 - seq_len,
            12 * 30 * 24 * 4 + 4 * 30 * 24 * 4 - seq_len,
        ]
    assert data_len is not None
    num_train = int(data_len * 0.7)
    num_test = int(data_len * 0.2)
    return [0, num_train - seq_len, data_len - num_test - seq_len]


def make_loaders(dataset_key: str, pred_len: int, seq_len: int, batch_size: int, data_root: Path):
    ds_cfg = dict(DATASETS[dataset_key])
    cycle = ds_cfg["cycle"]
    cls = ds_cfg["cls"]
    root = str(data_root)
    args = Namespace(
        root_path=root,
        data_path=ds_cfg["file"],
        seq_len=seq_len,
        label_len=LABEL_LEN,
        pred_len=pred_len,
        features="M",
        target="OT",
        embed="timeF",
        freq=ds_cfg["freq"],
        seasonal_patterns="Monthly",
        augmentation_ratio=0,
        cycle=cycle,
        data=ds_cfg["data"],
    )
    DataCls = {
        "hour": Dataset_ETT_hour,
        "minute": Dataset_ETT_minute,
        "custom": Dataset_Custom,
        "solar": Dataset_Solar,
    }[cls]

    data_len = None
    if cls in ("custom", "solar"):
        path = data_root / ds_cfg["file"]
        if cls == "custom":
            import pandas as pd
            data_len = len(pd.read_csv(path))
        else:
            with open(path, "r", encoding="utf-8") as f:
                data_len = sum(1 for _ in f)

    b1s = border1s_for(cls, seq_len, data_len)
    type_map = {"train": 0, "val": 1, "test": 2}
    loaders = {}
    for flag in ("train", "val", "test"):
        ds = DataCls(
            args=args,
            root_path=root,
            data_path=ds_cfg["file"],
            flag=flag,
            size=[seq_len, LABEL_LEN, pred_len],
            features="M",
            target="OT",
            timeenc=1,
            freq=ds_cfg["freq"],
        )
        wrapped = CycleDataset(ds, cycle_base=b1s[type_map[flag]], cycle_len=cycle)
        loaders[flag] = (
            wrapped,
            DataLoader(
                wrapped,
                batch_size=batch_size,
                shuffle=(flag == "train"),
                num_workers=0,
                drop_last=False,
            ),
        )
    return loaders, ds_cfg


def build_phaseot(pred_len: int, seq_len: int, ds_cfg: dict, cfg: dict) -> nn.Module:
    from models.PhaseOT import Model
    mode = cfg.get("phase_resolution_mode", "full_phaseot")
    ns = Namespace(
        seq_len=seq_len, pred_len=pred_len, enc_in=ds_cfg["enc_in"],
        cycle_len=ds_cfg["cycle"], cycle=ds_cfg["cycle"],
        d_model=cfg.get("d_model", 128), d_ff=cfg.get("d_ff", 256),
        e_layers=cfg.get("e_layers", 2), dropout=cfg.get("dropout", ds_cfg["dropout"]),
        phase_radius=cfg.get("phase_radius", 5),
        transport_latent_dim=cfg.get("transport_latent_dim", ds_cfg["transport_latent_dim"]),
        sinkhorn_iterations=cfg.get("sinkhorn_iterations", 8),
        sinkhorn_epsilon=cfg.get("sinkhorn_epsilon", 0.15),
        channel_rank=cfg.get("channel_rank", ds_cfg["channel_rank"]),
        interaction_hidden=cfg.get("interaction_hidden", 32),
        use_revin=1, revin_affine=1, use_direct_skip=1,
        use_phase_retrieval=0 if mode == "no_phaseot" else 1,
        phase_resolution_mode=mode,
        forecast_head_type=cfg.get("forecast_head_type", "mlp"),
        forecast_head_n_heads=cfg.get("forecast_head_n_heads", 4),
        transport_entropy_weight=0.0, transport_smoothness_weight=1e-3,
        transport_monotonicity_weight=1e-3, transport_orthogonality_weight=1e-4,
    )
    model = Model(ns)
    model.pred_len = pred_len
    return model


def remap_phaseot_state_dict(state_dict: dict) -> dict:
    if any(k.startswith("forecast_head.") for k in state_dict):
        return state_dict
    out = {}
    for k, v in state_dict.items():
        if k.startswith("input_projection."):
            out["forecast_head." + k] = v
        elif k.startswith("host_layers."):
            out["forecast_head.layers." + k[len("host_layers."):]] = v
        elif k.startswith("output_norm.") or k.startswith("output_projection."):
            out["forecast_head." + k] = v
        else:
            out[k] = v
    return out


def load_config(display_dataset: str, pred_len: int) -> dict:
    path = ROOT / "configs" / display_dataset / f"pl{pred_len}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def train_member(dataset_key: str, pred_len: int, seed: int, device: torch.device, data_root: Path, out_dir: Path, cfg: dict) -> dict:
    set_seed(seed)
    ds_cfg = DATASETS[dataset_key]
    seq_len = int(cfg.get("seq_len", SEQ_LEN))
    bs = batch_size_for(ds_cfg, pred_len, seq_len)
    loaders, ds_cfg = make_loaders(dataset_key, pred_len, seq_len, bs, data_root)
    run_cfg = {**cfg, "seed": seed, "dataset": dataset_key, "phase_resolution_mode": cfg.get("phase_resolution_mode", "full_phaseot")}
    model = build_phaseot(pred_len, seq_len, ds_cfg, run_cfg).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=1e-4)
    mse_c, mae_c = nn.MSELoss(), nn.L1Loss()
    epochs, patience = int(cfg.get("train_epochs", 60)), int(cfg.get("patience", 18))
    aux_w = 0.0 if run_cfg.get("phase_resolution_mode") == "no_phaseot" else float(cfg.get("aux_w", 0.05))
    best_val, best_state, bad = float("inf"), None, 0
    run_desc = f"{dataset_key} pl={pred_len} seed={seed}"
    epoch_bar = tqdm(range(1, epochs + 1), desc=run_desc, unit="epoch", leave=False)
    for ep in epoch_bar:
        lr = cfg["learning_rate"] / 2 * (1 + math.cos((ep - 1) / max(epochs, 1) * math.pi))
        for g in optim.param_groups:
            g["lr"] = lr
        model.train()
        for batch_x, batch_y, *_m, cycle_index in tqdm(
            loaders["train"][1], desc=f"{run_desc} train", leave=False, unit="batch"
        ):
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float().to(device)
            cycle_index = cycle_index.long().to(device)
            optim.zero_grad()
            outputs, aux = forward_model(model, batch_x, cycle_index, is_training=True)
            outputs = outputs[:, -pred_len:, :]
            target = batch_y[:, -pred_len:, :]
            loss = mae_c(outputs, target) + aux_w * aux
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch_x, batch_y, *_m, cycle_index in loaders["val"][1]:
                batch_x = batch_x.float().to(device)
                batch_y = batch_y.float().to(device)
                cycle_index = cycle_index.long().to(device)
                outputs, _ = forward_model(model, batch_x, cycle_index)
                val_losses.append(mse_c(outputs[:, -pred_len:, :], batch_y[:, -pred_len:, :]).item())
        vali = float(np.mean(val_losses)) if val_losses else float("inf")
        epoch_bar.set_postfix_str(f"val_mse={vali:.4f}", refresh=False)
        if vali < best_val - 1e-6:
            best_val, best_state, bad = vali, {k: v.cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for batch_x, batch_y, *_m, cycle_index in tqdm(
            loaders["test"][1], desc=f"{run_desc} test", leave=False, unit="batch"
        ):
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float().to(device)
            cycle_index = cycle_index.long().to(device)
            outputs, _ = forward_model(model, batch_x, cycle_index)
            preds.append(outputs[:, -pred_len:, :].cpu().numpy())
            trues.append(batch_y[:, -pred_len:, :].cpu().numpy())
    preds = np.concatenate(preds, 0)
    trues = np.concatenate(trues, 0)
    mae, mse, *_ = metric(preds, trues)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"PhaseOT_{dataset_key}_{pred_len}_seed{seed}.pth"
    torch.save({
        "model_state_dict": best_state or model.state_dict(),
        "config": run_cfg,
        "dataset": dataset_key,
        "prediction_length": pred_len,
        "seed": seed,
    }, ckpt_path)
    return {"dataset": dataset_key, "pred_len": pred_len, "seed": seed, "mse": float(mse), "mae": float(mae), "checkpoint": str(ckpt_path)}
