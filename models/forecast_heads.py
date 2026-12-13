"""Pluggable forecasting heads for PhaseOT (input: fused history [B,T,C] -> [B,H,C])."""
from __future__ import annotations

import torch
import torch.nn as nn

from models.DLinear import series_decomp


class ForecastHostBlock(nn.Module):
    """Residual forecasting MLP block (default PhaseOT host layer)."""

    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.ffn(self.norm(x))


class MLPForecastHead(nn.Module):
    """Default PhaseOT host: seq_len -> d_model MLP stack -> pred_len (per channel)."""

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        num_channels: int,
        d_model: int = 128,
        d_ff: int = 256,
        e_layers: int = 2,
        dropout: float = 0.1,
        **_kwargs,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Linear(seq_len, d_model)
        self.layers = nn.ModuleList(
            [ForecastHostBlock(d_model, d_ff, dropout) for _ in range(max(1, int(e_layers)))]
        )
        self.output_norm = nn.LayerNorm(d_model)
        self.output_projection = nn.Linear(d_model, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.input_projection(x.transpose(1, 2))
        for layer in self.layers:
            hidden = layer(hidden)
        prediction = self.output_projection(self.output_norm(hidden))
        return prediction.transpose(1, 2)


class LinearForecastHead(nn.Module):
    """Per-channel linear map seq_len -> pred_len."""

    def __init__(self, seq_len: int, pred_len: int, num_channels: int, **_kwargs) -> None:
        super().__init__()
        self.proj = nn.Linear(seq_len, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x.transpose(1, 2)).transpose(1, 2)


class DLinearForecastHead(nn.Module):
    """Decomposition-linear head (seasonal + trend branches)."""

    def __init__(self, seq_len: int, pred_len: int, num_channels: int, **_kwargs) -> None:
        super().__init__()
        self.decomposition = series_decomp(kernel_size=25)
        self.seasonal = nn.Linear(seq_len, pred_len)
        self.trend = nn.Linear(seq_len, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seasonal_init, trend_init = self.decomposition(x)
        seasonal_init = seasonal_init.transpose(1, 2)
        trend_init = trend_init.transpose(1, 2)
        seasonal_out = self.seasonal(seasonal_init)
        trend_out = self.trend(trend_init)
        return (seasonal_out + trend_out).transpose(1, 2)


class TransformerForecastHead(nn.Module):
    """Lightweight transformer over channel tokens (each channel embeds its history)."""

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        num_channels: int,
        d_model: int = 128,
        d_ff: int = 256,
        e_layers: int = 2,
        dropout: float = 0.1,
        n_heads: int = 4,
        **_kwargs,
    ) -> None:
        super().__init__()
        n_heads = min(int(n_heads), d_model)
        while d_model % n_heads != 0 and n_heads > 1:
            n_heads -= 1
        self.input_projection = nn.Linear(seq_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=max(1, int(e_layers)))
        self.output_norm = nn.LayerNorm(d_model)
        self.output_projection = nn.Linear(d_model, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.input_projection(x.transpose(1, 2))
        hidden = self.encoder(hidden)
        prediction = self.output_projection(self.output_norm(hidden))
        return prediction.transpose(1, 2)


HEAD_REGISTRY: dict[str, type[nn.Module]] = {
    "mlp": MLPForecastHead,
    "linear": LinearForecastHead,
    "dlinear": DLinearForecastHead,
    "transformer": TransformerForecastHead,
}

HEAD_ALIASES = {
    "default": "mlp",
    "phaseot": "mlp",
    "mlp2": "mlp",
    "decomp-linear": "dlinear",
    "decomp_linear": "dlinear",
    "trans": "transformer",
}


def normalize_head_type(head_type: str) -> str:
    key = head_type.strip().lower()
    key = HEAD_ALIASES.get(key, key)
    if key not in HEAD_REGISTRY:
        raise ValueError(f"Unknown forecast head '{head_type}'. Choose from {list(HEAD_REGISTRY)}")
    return key


def build_forecast_head(head_type: str, **kwargs) -> nn.Module:
    key = normalize_head_type(head_type)
    return HEAD_REGISTRY[key](**kwargs)


def available_head_types() -> list[str]:
    return list(HEAD_REGISTRY)
