"""PhaseOT training and evaluation helpers."""
from __future__ import annotations

from argparse import Namespace

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from tqdm.auto import tqdm

from utils.metrics import metric


def model_cycle_len(model: nn.Module) -> int:
    if hasattr(model, "retriever") and model.retriever is not None:
        return int(model.retriever.cycle_len)
    if hasattr(model, "cycle_len"):
        return int(model.cycle_len)
    raise AttributeError("Cannot resolve cycle_len from model")


class CycleDataset(Dataset):
    def __init__(self, base_ds, cycle_base: int, cycle_len: int):
        self.base_ds = base_ds
        self.cycle_base = cycle_base
        self.cycle_len = cycle_len

    def __len__(self):
        return len(self.base_ds)

    def __getitem__(self, index):
        seq_x, seq_y, seq_x_mark, seq_y_mark = self.base_ds[index]
        cycle_index = (self.cycle_base + index) % self.cycle_len
        return seq_x, seq_y, seq_x_mark, seq_y_mark, cycle_index


def forward_phaseot(model, batch_x, cycle_index, is_training: bool = False):
    out, aux = model(batch_x, None, is_training=is_training, cycle_index=cycle_index)
    return out, aux


def predict_ensemble(models, loader, pred_len: int, device: torch.device, desc: str | None = None):
    preds_list, trues = [], None
    n_models = len(models)
    for mi, model in enumerate(models):
        model.eval()
        preds, t_buf = [], []
        member_desc = f"{desc} [{mi + 1}/{n_models}]" if desc else f"member {mi + 1}/{n_models}"
        with torch.no_grad():
            for batch in tqdm(loader, desc=member_desc, leave=False, unit="batch"):
                batch_x, batch_y, *_m, cycle_index = batch
                batch_x = batch_x.float().to(device)
                batch_y = batch_y.float().to(device)
                cycle_index = cycle_index.long().to(device)
                out, _ = forward_phaseot(model, batch_x, cycle_index)
                preds.append(out[:, -pred_len:, :].cpu().numpy())
                if mi == 0:
                    t_buf.append(batch_y[:, -pred_len:, :].cpu().numpy())
        preds_list.append(np.concatenate(preds, 0))
        if mi == 0:
            trues = np.concatenate(t_buf, 0)
    ens = np.mean(preds_list, axis=0)
    mae, mse, *_ = metric(ens, trues)
    return float(mse), float(mae), ens, trues
