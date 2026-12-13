"""
PhaseOT
=======

Phase-Superposition Optimal Transport for
Multivariate Time-Series Forecasting.

Important:
    PhaseOT is a classical neural architecture for phase-aware
    multivariate time-series forecasting.

Core mechanism:
    1. Retrieve neighboring temporal-phase hypotheses from a learnable
       global cycle memory.
    2. Construct value-, slope-, curvature-, and phase-aware costs.
    3. Estimate a phase-superposition distribution using differentiable
       entropic Sinkhorn transport.
    4. Resolve the phase hypotheses into a barycentric global state.
    5. Estimate confidence from transport cost and phase uncertainty.
    6. Fuse the resolved phase state with the local history.
    7. Produce the multivariate forecast through a residual host model.

Input:
    x:
        Float tensor [B, seq_len, C].

    cycle_index:
        Scalar or tensor [B]. It represents the cycle phase of the
        first observation in each input window.

        Example:
            For hourly data with cycle_len=24, cycle_index may be
            the hour-of-day corresponding to x[:, 0, :].

    masks:
        Optional Boolean tensor [B, seq_len, C].
        True means observed; False means missing.

Output:
    prediction:
        Float tensor [B, pred_len, C].

    auxiliary_loss:
        Scalar regularization loss.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


PHASE_RESOLUTION_MODES = (
    "no_phaseot",
    "fixed_phase",
    "nearest",
    "row_softmax",
    "ot_uniform",
    "full_phaseot",
)

MODE_DISPLAY_NAMES = {
    "no_phaseot": "No PhaseOT",
    "fixed_phase": r"Fixed Phase ($K{=}1$)",
    "nearest": "Nearest",
    "row_softmax": "Row Softmax",
    "ot_uniform": "OT Uniform",
    "full_phaseot": "Full PhaseOT",
}


def normalize_phase_resolution_mode(mode: str) -> str:
    """Validate and canonicalize phase-resolution ablation mode."""

    mode = str(mode).strip().lower()

    aliases = {
        "full": "full_phaseot",
        "full_phaseot": "full_phaseot",
        "none": "no_phaseot",
        "no_phase": "no_phaseot",
        "no_phaseot": "no_phaseot",
        "fixed": "fixed_phase",
        "fixed_phase": "fixed_phase",
        "k1": "fixed_phase",
    }

    mode = aliases.get(mode, mode)

    if mode not in PHASE_RESOLUTION_MODES:
        raise ValueError(
            f"phase_resolution_mode must be one of {PHASE_RESOLUTION_MODES}, "
            f"received {mode!r}."
        )

    return mode


def uses_sinkhorn(mode: str) -> bool:
    """Return True when the mode should invoke the learned Sinkhorn solver."""

    return normalize_phase_resolution_mode(mode) == "full_phaseot"


# ============================================================
# Utilities
# ============================================================


def as_bool(value) -> bool:
    """Convert common configuration values to Boolean."""

    if isinstance(value, str):
        return value.lower() in {
            "1",
            "true",
            "yes",
            "y",
            "on",
        }

    if isinstance(value, (int, float)):
        return bool(int(value))

    return bool(value)


def first_difference(
    x: torch.Tensor,
    dim: int = 1,
) -> torch.Tensor:
    """Length-preserving first-order difference."""

    first = x.select(
        dim,
        0,
    ).unsqueeze(dim)

    return torch.diff(
        x,
        dim=dim,
        prepend=first,
    )


def second_difference(
    x: torch.Tensor,
    dim: int = 1,
) -> torch.Tensor:
    """Length-preserving second-order difference."""

    return first_difference(
        first_difference(
            x,
            dim=dim,
        ),
        dim=dim,
    )


# ============================================================
# Reversible Instance Normalization
# ============================================================


class RevIN(nn.Module):
    """Masked reversible instance normalization."""

    def __init__(
        self,
        num_features: int,
        affine: bool = True,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()

        self.num_features = int(
            num_features
        )

        self.affine = bool(
            affine
        )

        self.eps = float(
            eps
        )

        if self.affine:
            self.weight = nn.Parameter(
                torch.ones(
                    1,
                    1,
                    self.num_features,
                )
            )

            self.bias = nn.Parameter(
                torch.zeros(
                    1,
                    1,
                    self.num_features,
                )
            )

        else:
            self.register_parameter(
                "weight",
                None,
            )

            self.register_parameter(
                "bias",
                None,
            )

    def normalize(
        self,
        x: torch.Tensor,
        mask: Optional[
            torch.Tensor
        ] = None,
    ) -> Tuple[
        torch.Tensor,
        Tuple[
            torch.Tensor,
            torch.Tensor,
        ],
    ]:
        """Normalize each sample and variable across time."""

        if mask is None:
            mean = x.mean(
                dim=1,
                keepdim=True,
            )

            variance = x.var(
                dim=1,
                keepdim=True,
                correction=0,
            )

            normalized = (
                x - mean
            ) / torch.sqrt(
                variance + self.eps
            )

        else:
            observed = mask.to(
                dtype=x.dtype
            )

            count = observed.sum(
                dim=1,
                keepdim=True,
            ).clamp_min(
                1.0
            )

            mean = (
                x * observed
            ).sum(
                dim=1,
                keepdim=True,
            ) / count

            variance = (
                (x - mean).square()
                * observed
            ).sum(
                dim=1,
                keepdim=True,
            ) / count

            normalized = (
                x - mean
            ) / torch.sqrt(
                variance + self.eps
            )

            normalized = (
                normalized
                * observed
            )

        mean = mean.detach()

        standard_deviation = torch.sqrt(
            variance + self.eps
        ).detach()

        if self.affine:
            normalized = (
                normalized
                * self.weight
                + self.bias
            )

        if mask is not None:
            normalized = (
                normalized
                * mask.to(
                    dtype=x.dtype
                )
            )

        return normalized, (
            mean,
            standard_deviation,
        )

    def denormalize(
        self,
        x: torch.Tensor,
        state: Tuple[
            torch.Tensor,
            torch.Tensor,
        ],
    ) -> torch.Tensor:
        """Restore the original input scale."""

        mean, standard_deviation = state

        if self.affine:
            safe_weight = torch.where(
                self.weight >= 0,
                self.weight.clamp_min(
                    self.eps
                ),
                self.weight.clamp_max(
                    -self.eps
                ),
            )

            x = (
                x - self.bias
            ) / safe_weight

        return (
            x * standard_deviation
            + mean
        )


# ============================================================
# Structural Phase Cost
# ============================================================


class StructuralTransportCost(nn.Module):
    """Construct phase-hypothesis alignment costs.

    The structural cost contains:

        1. latent value mismatch;
        2. latent slope mismatch;
        3. latent curvature mismatch;
        4. phase-displacement penalty.
    """

    def __init__(
        self,
        num_channels: int,
        latent_dim: int,
        value_weight: float = 1.0,
        slope_weight: float = 0.5,
        curvature_weight: float = 0.25,
        position_weight: float = 0.1,
    ) -> None:
        super().__init__()

        self.num_channels = int(
            num_channels
        )

        self.latent_dim = int(
            latent_dim
        )

        self.local_projection = nn.Linear(
            self.num_channels,
            self.latent_dim,
            bias=False,
        )

        self.memory_projection = nn.Linear(
            self.num_channels,
            self.latent_dim,
            bias=False,
        )

        initial_weights = torch.tensor(
            [
                float(value_weight),
                float(slope_weight),
                float(curvature_weight),
                float(position_weight),
            ],
            dtype=torch.float32,
        ).clamp_min(
            1e-6
        )

        # Inverse softplus initialization.
        self.raw_cost_weights = nn.Parameter(
            torch.log(
                torch.expm1(
                    initial_weights
                )
            )
        )

    def positive_weights(
        self,
    ) -> torch.Tensor:
        """Return learned positive cost coefficients."""

        return F.softplus(
            self.raw_cost_weights
        )

    def forward(
        self,
        x: torch.Tensor,
        candidates: torch.Tensor,
        normalized_offsets: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Compute structural phase costs.

        Args:
            x:
                Local history [B, T, C].

            candidates:
                Phase hypotheses [B, T, K, C].

            normalized_offsets:
                Relative phase positions [K].

        Returns:
            cost:
                [B, T, K].

            local_latent:
                [B, T, R].

            candidate_latent:
                [B, T, K, R].
        """

        local_latent = (
            self.local_projection(
                x
            )
        )

        candidate_latent = (
            self.memory_projection(
                candidates
            )
        )

        local_slope = first_difference(
            local_latent,
            dim=1,
        )

        candidate_slope = first_difference(
            candidate_latent,
            dim=1,
        )

        local_curvature = second_difference(
            local_latent,
            dim=1,
        )

        candidate_curvature = second_difference(
            candidate_latent,
            dim=1,
        )

        value_cost = (
            local_latent[
                :,
                :,
                None,
                :,
            ]
            - candidate_latent
        ).square().mean(
            dim=-1
        )

        slope_cost = (
            local_slope[
                :,
                :,
                None,
                :,
            ]
            - candidate_slope
        ).square().mean(
            dim=-1
        )

        curvature_cost = (
            local_curvature[
                :,
                :,
                None,
                :,
            ]
            - candidate_curvature
        ).square().mean(
            dim=-1
        )

        position_cost = (
            normalized_offsets.square()[
                None,
                None,
                :,
            ]
            .expand_as(
                value_cost
            )
        )

        weights = self.positive_weights()

        cost = (
            weights[0] * value_cost
            + weights[1] * slope_cost
            + weights[2] * curvature_cost
            + weights[3] * position_cost
        )

        # Sample-wise cost normalization improves Sinkhorn stability.
        cost_scale = (
            cost.detach()
            .mean(
                dim=(1, 2),
                keepdim=True,
            )
            .clamp_min(
                1e-6
            )
        )

        cost = cost / cost_scale

        return (
            cost,
            local_latent,
            candidate_latent,
        )

    def orthogonality_loss(
        self,
    ) -> torch.Tensor:
        """Encourage distinct latent phase-relation directions."""

        local_basis = F.normalize(
            self.local_projection.weight,
            p=2,
            dim=-1,
        )

        memory_basis = F.normalize(
            self.memory_projection.weight,
            p=2,
            dim=-1,
        )

        identity = torch.eye(
            self.latent_dim,
            device=local_basis.device,
            dtype=local_basis.dtype,
        )

        local_gram = (
            local_basis
            @ local_basis.transpose(
                0,
                1,
            )
        )

        memory_gram = (
            memory_basis
            @ memory_basis.transpose(
                0,
                1,
            )
        )

        return 0.5 * (
            (
                local_gram
                - identity
            ).square().mean()
            + (
                memory_gram
                - identity
            ).square().mean()
        )


# ============================================================
# Entropic Phase-Superposition Transport
# ============================================================


class LogSinkhornTransport(nn.Module):
    """Log-domain Sinkhorn transport over phase hypotheses.

    Transport shape:
        [B, T, K]

    T:
        Local historical positions.

    K:
        Neighboring phase hypotheses.

    A learned sample-level phase prior provides the column marginal.
    """

    def __init__(
        self,
        num_offsets: int,
        latent_dim: int,
        iterations: int = 8,
        epsilon: float = 0.15,
        prior_hidden: int = 64,
    ) -> None:
        super().__init__()

        if num_offsets <= 0:
            raise ValueError(
                "num_offsets must be positive."
            )

        if iterations <= 0:
            raise ValueError(
                "iterations must be positive."
            )

        if epsilon <= 0:
            raise ValueError(
                "epsilon must be positive."
            )

        self.num_offsets = int(
            num_offsets
        )

        self.iterations = int(
            iterations
        )

        self.epsilon = float(
            epsilon
        )

        self.offset_prior = nn.Sequential(
            nn.Linear(
                2 * latent_dim,
                prior_hidden,
            ),
            nn.GELU(),
            nn.Linear(
                prior_hidden,
                self.num_offsets,
            ),
        )

    def forward(
        self,
        cost: torch.Tensor,
        local_latent: torch.Tensor,
        candidate_latent: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
    ]:
        """Calculate the phase-superposition distribution."""

        if cost.ndim != 3:
            raise ValueError(
                "Expected cost [B,T,K], "
                f"received {tuple(cost.shape)}."
            )

        batch_size, time_steps, num_offsets = cost.shape

        if num_offsets != self.num_offsets:
            raise ValueError(
                f"Expected K={self.num_offsets}, "
                f"received K={num_offsets}."
            )

        local_context = (
            local_latent.mean(
                dim=1
            )
        )

        candidate_context = (
            candidate_latent.mean(
                dim=(1, 2)
            )
        )

        prior_logits = self.offset_prior(
            torch.cat(
                [
                    local_context,
                    candidate_context,
                ],
                dim=-1,
            )
        )

        phase_prior = F.softmax(
            prior_logits,
            dim=-1,
        )

        original_dtype = cost.dtype

        # Float32 is safer under automatic mixed precision.
        cost_float = cost.float()

        prior_float = (
            phase_prior.float()
            .clamp_min(
                1e-8
            )
        )

        log_kernel = (
            -cost_float
            / self.epsilon
        )

        uniform_time_mass = (
            1.0
            / float(
                time_steps
            )
        )

        log_a = torch.full(
            (
                batch_size,
                time_steps,
            ),
            fill_value=torch.log(
                torch.tensor(
                    uniform_time_mass,
                    device=cost.device,
                    dtype=torch.float32,
                )
            ).item(),
            device=cost.device,
            dtype=torch.float32,
        )

        log_b = prior_float.log()

        log_u = torch.zeros_like(
            log_a
        )

        log_v = torch.zeros_like(
            log_b
        )

        for _ in range(
            self.iterations
        ):
            log_u = (
                log_a
                - torch.logsumexp(
                    log_kernel
                    + log_v[
                        :,
                        None,
                        :,
                    ],
                    dim=-1,
                )
            )

            log_v = (
                log_b
                - torch.logsumexp(
                    log_kernel
                    + log_u[
                        :,
                        :,
                        None,
                    ],
                    dim=1,
                )
            )

        log_plan = (
            log_kernel
            + log_u[
                :,
                :,
                None,
            ]
            + log_v[
                :,
                None,
                :,
            ]
        )

        transport_plan = torch.exp(
            log_plan
        )

        phase_weights = (
            transport_plan
            / transport_plan.sum(
                dim=-1,
                keepdim=True,
            ).clamp_min(
                1e-8
            )
        )

        return (
            phase_weights.to(
                original_dtype
            ),
            phase_prior.to(
                original_dtype
            ),
        )


# ============================================================
# Measurement-Inspired Phase Fusion
# ============================================================


class TransportInteraction(nn.Module):
    """Fuse local history with the resolved phase state.

    Interaction features:

        x
        resolved phase state
        x - resolved phase state
        x * resolved phase state
        slope mismatch

    A low-rank C -> r -> C mapping introduces multivariate interaction.
    """

    def __init__(
        self,
        num_channels: int,
        local_hidden: int = 32,
        channel_rank: int = 16,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.num_channels = int(
            num_channels
        )

        channel_rank = max(
            1,
            min(
                int(channel_rank),
                self.num_channels,
            ),
        )

        self.local_update = nn.Sequential(
            nn.Linear(
                5,
                local_hidden,
            ),
            nn.GELU(),
            nn.Dropout(
                dropout
            ),
            nn.Linear(
                local_hidden,
                1,
            ),
        )

        self.local_gate = nn.Sequential(
            nn.Linear(
                4,
                local_hidden,
            ),
            nn.GELU(),
            nn.Linear(
                local_hidden,
                1,
            ),
            nn.Sigmoid(),
        )

        self.channel_down = nn.Linear(
            self.num_channels,
            channel_rank,
            bias=False,
        )

        self.channel_up = nn.Linear(
            channel_rank,
            self.num_channels,
            bias=False,
        )

        self.dropout = nn.Dropout(
            dropout
        )

        self.channel_scale = nn.Parameter(
            torch.tensor(
                0.1
            )
        )

        self.residual_scale = nn.Parameter(
            torch.tensor(
                0.1
            )
        )

    def forward(
        self,
        x: torch.Tensor,
        aligned_memory: torch.Tensor,
        confidence: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Apply confidence-controlled phase-state resolution."""

        difference = (
            x - aligned_memory
        )

        slope_difference = (
            first_difference(
                x,
                dim=1,
            )
            - first_difference(
                aligned_memory,
                dim=1,
            )
        )

        interaction_features = torch.stack(
            [
                x,
                aligned_memory,
                difference,
                x * aligned_memory,
                slope_difference,
            ],
            dim=-1,
        )

        update = (
            self.local_update(
                interaction_features
            )
            .squeeze(-1)
        )

        # Scalable cross-variable interaction.
        channel_context = self.channel_up(
            F.gelu(
                self.channel_down(
                    update
                )
            )
        )

        update = (
            update
            + torch.tanh(
                self.channel_scale
            )
            * channel_context
        )

        confidence_per_channel = (
            confidence.expand_as(
                x
            )
        )

        gate_features = torch.stack(
            [
                x,
                aligned_memory,
                difference.abs(),
                confidence_per_channel,
            ],
            dim=-1,
        )

        gate = (
            self.local_gate(
                gate_features
            )
            .squeeze(-1)
        )

        fused = (
            x
            + torch.tanh(
                self.residual_scale
            )
            * confidence_per_channel
            * gate
            * self.dropout(
                update
            )
        )

        return (
            fused,
            update,
            gate,
        )


# ============================================================
# Phase Retriever
# ============================================================


class PhaseRetriever(nn.Module):
    """Phase-superposition optimal-transport retrieval block."""

    def __init__(
        self,
        seq_len: int,
        num_channels: int,
        cycle_len: int = 24,
        phase_radius: int = 3,
        latent_dim: int = 16,
        sinkhorn_iterations: int = 8,
        sinkhorn_epsilon: float = 0.15,
        interaction_hidden: int = 32,
        channel_rank: int = 16,
        dropout: float = 0.1,
        value_weight: float = 1.0,
        slope_weight: float = 0.5,
        curvature_weight: float = 0.25,
        position_weight: float = 0.1,
        entropy_weight: float = 0.0,
        smoothness_weight: float = 1e-3,
        monotonicity_weight: float = 1e-3,
        orthogonality_weight: float = 1e-4,
        phase_resolution_mode: str = "full_phaseot",
    ) -> None:
        super().__init__()

        self.phase_resolution_mode = normalize_phase_resolution_mode(
            phase_resolution_mode
        )

        if self.phase_resolution_mode == "fixed_phase":
            phase_radius = 0

        if seq_len <= 0:
            raise ValueError(
                "seq_len must be positive."
            )

        if num_channels <= 0:
            raise ValueError(
                "num_channels must be positive."
            )

        if cycle_len <= 0:
            raise ValueError(
                "cycle_len must be positive."
            )

        if phase_radius < 0:
            raise ValueError(
                "phase_radius cannot be negative."
            )

        if latent_dim <= 0:
            raise ValueError(
                "latent_dim must be positive."
            )

        if (
            self.phase_resolution_mode == "fixed_phase"
            and phase_radius != 0
        ):
            raise ValueError(
                "fixed_phase requires phase_radius=0 (K=1, Delta={0})."
            )

        self.seq_len = int(
            seq_len
        )

        self.num_channels = int(
            num_channels
        )

        self.cycle_len = int(
            cycle_len
        )

        self.phase_radius = int(
            phase_radius
        )

        self.num_offsets = (
            2 * self.phase_radius
            + 1
        )

        self.entropy_weight = float(
            entropy_weight
        )

        self.smoothness_weight = float(
            smoothness_weight
        )

        self.monotonicity_weight = float(
            monotonicity_weight
        )

        self.orthogonality_weight = float(
            orthogonality_weight
        )

        # Kept unchanged for checkpoint compatibility.
        self.global_cycle_memory = nn.Parameter(
            torch.empty(
                self.cycle_len,
                self.num_channels,
            )
        )

        nn.init.normal_(
            self.global_cycle_memory,
            mean=0.0,
            std=0.02,
        )

        # Kept unchanged for checkpoint compatibility.
        self.memory_refinement = nn.Conv1d(
            in_channels=self.num_channels,
            out_channels=self.num_channels,
            kernel_size=3,
            padding=1,
            groups=self.num_channels,
            bias=False,
        )

        self.cost_builder = StructuralTransportCost(
            num_channels=self.num_channels,
            latent_dim=latent_dim,
            value_weight=value_weight,
            slope_weight=slope_weight,
            curvature_weight=curvature_weight,
            position_weight=position_weight,
        )

        self.sinkhorn_iterations = int(
            sinkhorn_iterations
        )

        self.sinkhorn_epsilon = float(
            sinkhorn_epsilon
        )

        if uses_sinkhorn(
            self.phase_resolution_mode
        ):
            self.transport_solver = LogSinkhornTransport(
                num_offsets=self.num_offsets,
                latent_dim=latent_dim,
                iterations=self.sinkhorn_iterations,
                epsilon=self.sinkhorn_epsilon,
                prior_hidden=max(
                    32,
                    2 * latent_dim,
                ),
            )
        else:
            self.transport_solver = None

        self.interaction = TransportInteraction(
            num_channels=self.num_channels,
            local_hidden=interaction_hidden,
            channel_rank=channel_rank,
            dropout=dropout,
        )

        offsets = torch.arange(
            -self.phase_radius,
            self.phase_radius + 1,
            dtype=torch.float32,
        )

        self.register_buffer(
            "phase_offsets",
            offsets,
            persistent=False,
        )

    def prepare_cycle_index(
        self,
        cycle_index: Optional[
            torch.Tensor
        ],
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Prepare one cycle phase for every input window."""

        if cycle_index is None:
            cycle_index = torch.zeros(
                batch_size,
                device=device,
                dtype=torch.long,
            )

        else:
            cycle_index = torch.as_tensor(
                cycle_index,
                device=device,
                dtype=torch.long,
            ).reshape(
                -1
            )

            if cycle_index.numel() == 1:
                cycle_index = cycle_index.expand(
                    batch_size
                )

            elif cycle_index.numel() != batch_size:
                raise ValueError(
                    "cycle_index must contain either one value "
                    f"or {batch_size} values, but received "
                    f"{cycle_index.numel()}."
                )

        return cycle_index.remainder(
            self.cycle_len
        )

    def retrieve_phase_hypotheses(
        self,
        cycle_index: torch.Tensor,
    ) -> torch.Tensor:
        """Retrieve neighboring phase hypotheses.

        Returns:
            hypotheses:
                [B, T, K, C].
        """

        batch_size = cycle_index.shape[
            0
        ]

        temporal_offsets = torch.arange(
            self.seq_len,
            device=cycle_index.device,
            dtype=torch.long,
        )

        phase_offsets = self.phase_offsets.to(
            device=cycle_index.device,
            dtype=torch.long,
        )

        retrieval_indices = (
            cycle_index[
                :,
                None,
                None,
            ]
            + temporal_offsets[
                None,
                :,
                None,
            ]
            + phase_offsets[
                None,
                None,
                :,
            ]
        ).remainder(
            self.cycle_len
        )

        # [B, T, K, C]
        hypotheses = (
            self.global_cycle_memory[
                retrieval_indices
            ]
        )

        # Refine each phase trajectory independently:
        #
        # [B, T, K, C] -> [B*K, C, T]
        hypotheses_channel_first = (
            hypotheses.permute(
                0,
                2,
                3,
                1,
            )
            .reshape(
                batch_size
                * self.num_offsets,
                self.num_channels,
                self.seq_len,
            )
        )

        hypotheses_channel_first = (
            self.memory_refinement(
                hypotheses_channel_first
            )
        )

        # [B*K, C, T] -> [B, T, K, C]
        hypotheses = (
            hypotheses_channel_first.reshape(
                batch_size,
                self.num_offsets,
                self.num_channels,
                self.seq_len,
            )
            .permute(
                0,
                3,
                1,
                2,
            )
            .contiguous()
        )

        return hypotheses

    @staticmethod
    def _nearest_weights(
        cost: torch.Tensor,
    ) -> torch.Tensor:
        """One-hot posterior over minimum-cost candidate per time step."""

        index = cost.argmin(
            dim=-1,
        )

        return F.one_hot(
            index,
            num_classes=cost.shape[-1],
        ).to(
            dtype=cost.dtype,
        )

    @staticmethod
    def _row_softmax_weights(
        cost: torch.Tensor,
    ) -> torch.Tensor:
        """Independent temporal softmax over candidates."""

        return F.softmax(
            -cost,
            dim=-1,
        )

    def _sinkhorn_uniform_weights(
        self,
        cost: torch.Tensor,
    ) -> torch.Tensor:
        """Sinkhorn OT with uniform source and candidate marginals."""

        batch_size, time_steps, num_offsets = cost.shape
        cost_float = cost.float()
        log_kernel = (
            -cost_float
            / self.sinkhorn_epsilon
        )

        log_a = torch.full(
            (
                batch_size,
                time_steps,
            ),
            -torch.log(
                torch.tensor(
                    float(time_steps),
                    device=cost.device,
                    dtype=torch.float32,
                )
            ).item(),
            device=cost.device,
            dtype=torch.float32,
        )

        log_b = torch.full(
            (
                batch_size,
                num_offsets,
            ),
            -torch.log(
                torch.tensor(
                    float(num_offsets),
                    device=cost.device,
                    dtype=torch.float32,
                )
            ).item(),
            device=cost.device,
            dtype=torch.float32,
        )

        log_u = torch.zeros_like(
            log_a
        )

        log_v = torch.zeros_like(
            log_b
        )

        for _ in range(
            self.sinkhorn_iterations
        ):
            log_u = (
                log_a
                - torch.logsumexp(
                    log_kernel
                    + log_v[
                        :,
                        None,
                        :,
                    ],
                    dim=-1,
                )
            )

            log_v = (
                log_b
                - torch.logsumexp(
                    log_kernel
                    + log_u[
                        :,
                        :,
                        None,
                    ],
                    dim=1,
                )
            )

        log_plan = (
            log_kernel
            + log_u[
                :,
                :,
                None,
            ]
            + log_v[
                :,
                None,
                :,
            ]
        )

        transport_plan = torch.exp(
            log_plan
        )

        return (
            transport_plan
            / transport_plan.sum(
                dim=-1,
                keepdim=True,
            ).clamp_min(
                1e-8
            )
        ).to(
            dtype=cost.dtype,
        )

    def resolve_phase_weights(
        self,
        cost: torch.Tensor,
        local_latent: torch.Tensor,
        candidate_latent: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
    ]:
        """Compute candidate posterior weights for the active ablation mode."""

        mode = self.phase_resolution_mode
        batch_size = cost.shape[0]
        num_offsets = cost.shape[-1]
        uniform_prior = torch.full(
            (
                batch_size,
                num_offsets,
            ),
            1.0 / float(num_offsets),
            device=cost.device,
            dtype=cost.dtype,
        )

        if mode == "fixed_phase":
            if num_offsets != 1:
                raise ValueError(
                    f"fixed_phase requires K=1, received K={num_offsets}."
                )

            weights = torch.ones(
                batch_size,
                cost.shape[1],
                1,
                device=cost.device,
                dtype=cost.dtype,
            )

            prior = torch.ones(
                batch_size,
                1,
                device=cost.device,
                dtype=cost.dtype,
            )

            return weights, prior

        if mode == "nearest":
            return (
                self._nearest_weights(
                    cost
                ),
                uniform_prior,
            )

        if mode == "row_softmax":
            weights = self._row_softmax_weights(
                cost
            )

            return (
                weights,
                weights.mean(
                    dim=1,
                ),
            )

        if mode == "ot_uniform":
            return (
                self._sinkhorn_uniform_weights(
                    cost
                ),
                uniform_prior,
            )

        if mode == "full_phaseot":
            if self.transport_solver is None:
                raise RuntimeError(
                    "full_phaseot requires transport_solver."
                )

            return self.transport_solver(
                cost=cost,
                local_latent=local_latent,
                candidate_latent=candidate_latent,
            )

        raise ValueError(
            f"Unsupported phase_resolution_mode: {mode}"
        )

    def compute_phase_confidence(
        self,
        phase_weights: torch.Tensor,
        cost: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Estimate confidence from phase uncertainty and matching cost."""

        expected_cost = (
            phase_weights
            * cost
        ).sum(
            dim=-1,
            keepdim=True,
        )

        sample_cost_scale = (
            expected_cost.detach()
            .mean(
                dim=1,
                keepdim=True,
            )
            .clamp_min(
                1e-6
            )
        )

        if (
            self.phase_resolution_mode == "fixed_phase"
            or self.num_offsets == 1
        ):
            normalized_entropy = torch.zeros_like(
                expected_cost
            )

            confidence = torch.exp(
                -expected_cost
                / sample_cost_scale
            )

        else:
            stable_weights = (
                phase_weights.clamp_min(
                    1e-9
                )
            )

            entropy_denominator = torch.log(
                torch.tensor(
                    float(
                        self.num_offsets
                    ),
                    device=phase_weights.device,
                    dtype=phase_weights.dtype,
                )
            )

            normalized_entropy = -(
                stable_weights
                * stable_weights.log()
            ).sum(
                dim=-1,
                keepdim=True,
            ) / entropy_denominator

            confidence = (
                torch.exp(
                    -expected_cost
                    / sample_cost_scale
                )
                * (
                    1.0
                    - normalized_entropy
                )
            )

        confidence = confidence.clamp(
            min=0.0,
            max=1.0,
        )

        return (
            confidence,
            expected_cost,
            normalized_entropy,
        )

    def compute_regularization(
        self,
        phase_weights: torch.Tensor,
        normalized_entropy: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        Dict[
            str,
            torch.Tensor,
        ],
    ]:
        """Compute phase-consistency regularization."""

        offsets = self.phase_offsets.to(
            device=phase_weights.device,
            dtype=phase_weights.dtype,
        )

        expected_offset = (
            phase_weights
            * offsets[
                None,
                None,
                :,
            ]
        ).sum(
            dim=-1
        )

        # Monotonic phase progression.
        if self.seq_len >= 2:
            temporal_position = torch.arange(
                self.seq_len,
                device=phase_weights.device,
                dtype=phase_weights.dtype,
            )[
                None,
                :,
            ]

            aligned_position = (
                temporal_position
                + expected_offset
            )

            monotonic_step = (
                aligned_position[
                    :,
                    1:,
                ]
                - aligned_position[
                    :,
                    :-1,
                ]
            )

            monotonicity_loss = F.relu(
                0.05
                - monotonic_step
            ).square().mean()

        else:
            monotonicity_loss = (
                phase_weights.new_zeros(
                    ()
                )
            )

        # Smooth evolution of the expected phase displacement.
        if self.seq_len >= 3:
            second_offset_difference = (
                expected_offset[
                    :,
                    2:,
                ]
                - 2.0
                * expected_offset[
                    :,
                    1:-1,
                ]
                + expected_offset[
                    :,
                    :-2,
                ]
            )

            smoothness_loss = (
                second_offset_difference
                .square()
                .mean()
            )

        else:
            smoothness_loss = (
                phase_weights.new_zeros(
                    ()
                )
            )

        entropy_loss = (
            normalized_entropy.mean()
        )

        orthogonality_loss = (
            self.cost_builder
            .orthogonality_loss()
        )

        auxiliary_loss = (
            self.entropy_weight
            * entropy_loss
            + self.smoothness_weight
            * smoothness_loss
            + self.monotonicity_weight
            * monotonicity_loss
            + self.orthogonality_weight
            * orthogonality_loss
        )

        diagnostics = {
            "expected_phase_offset": expected_offset,
            "phase_entropy_loss": entropy_loss,
            "phase_smoothness_loss": smoothness_loss,
            "phase_monotonicity_loss": monotonicity_loss,
            "phase_orthogonality_loss": orthogonality_loss,
        }

        return (
            auxiliary_loss,
            diagnostics,
        )

    def forward(
        self,
        x: torch.Tensor,
        cycle_index: Optional[
            torch.Tensor
        ] = None,
        masks: Optional[
            torch.Tensor
        ] = None,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        Dict[
            str,
            torch.Tensor,
        ],
    ]:
        """Apply phase-superposition transport retrieval."""

        if x.ndim != 3:
            raise ValueError(
                "Expected x [B,T,C], "
                f"received {tuple(x.shape)}."
            )

        batch_size, time_steps, channels = x.shape

        if time_steps != self.seq_len:
            raise ValueError(
                f"Expected seq_len={self.seq_len}, "
                f"received T={time_steps}."
            )

        if channels != self.num_channels:
            raise ValueError(
                f"Expected num_channels={self.num_channels}, "
                f"received C={channels}."
            )

        cycle_index = (
            self.prepare_cycle_index(
                cycle_index=cycle_index,
                batch_size=batch_size,
                device=x.device,
            )
        )

        # ----------------------------------------------------
        # Phase-hypothesis retrieval
        # ----------------------------------------------------

        phase_hypotheses = (
            self.retrieve_phase_hypotheses(
                cycle_index
            )
        )

        offset_normalizer = float(
            max(
                self.phase_radius,
                1,
            )
        )

        normalized_offsets = (
            self.phase_offsets.to(
                device=x.device,
                dtype=x.dtype,
            )
            / offset_normalizer
        )

        # ----------------------------------------------------
        # Structural phase cost
        # ----------------------------------------------------

        (
            cost,
            local_latent,
            candidate_latent,
        ) = self.cost_builder(
            x=x,
            candidates=phase_hypotheses,
            normalized_offsets=normalized_offsets,
        )

        # ----------------------------------------------------
        # Phase-superposition distribution
        # ----------------------------------------------------

        (
            phase_weights,
            phase_prior,
        ) = self.resolve_phase_weights(
            cost=cost,
            local_latent=local_latent,
            candidate_latent=candidate_latent,
        )

        # ----------------------------------------------------
        # Barycentric phase resolution
        # ----------------------------------------------------

        resolved_phase_state = (
            phase_weights.unsqueeze(
                -1
            )
            * phase_hypotheses
        ).sum(
            dim=2
        )

        # ----------------------------------------------------
        # Phase confidence
        # ----------------------------------------------------

        (
            phase_confidence,
            expected_cost,
            normalized_entropy,
        ) = self.compute_phase_confidence(
            phase_weights=phase_weights,
            cost=cost,
        )

        if masks is not None:
            observed_fraction = (
                masks.to(
                    dtype=x.dtype
                )
                .mean(
                    dim=-1,
                    keepdim=True,
                )
            )

            phase_confidence = (
                phase_confidence
                * observed_fraction
            )

        # ----------------------------------------------------
        # Measurement-inspired phase fusion
        # ----------------------------------------------------

        (
            fused_history,
            retrieval_update,
            retrieval_gate,
        ) = self.interaction(
            x=x,
            aligned_memory=resolved_phase_state,
            confidence=phase_confidence,
        )

        # ----------------------------------------------------
        # Auxiliary phase regularization
        # ----------------------------------------------------

        (
            auxiliary_loss,
            regularization_diagnostics,
        ) = self.compute_regularization(
            phase_weights=phase_weights,
            normalized_entropy=normalized_entropy,
        )

        diagnostics = {
            "phase_weights": phase_weights,
            "phase_prior": phase_prior,
            "phase_cost_matrix": cost,
            "expected_phase_cost": expected_cost,
            "resolved_phase_state": resolved_phase_state,
            "phase_confidence": phase_confidence,
            "phase_entropy": normalized_entropy,
            "retrieval_update": retrieval_update,
            "retrieval_gate": retrieval_gate,

            # Backward-compatible CycOT diagnostic aliases.
            "transport_weights": phase_weights,
            "offset_prior": phase_prior,
            "transport_cost_matrix": cost,
            "expected_transport_cost": expected_cost,
            "aligned_memory": resolved_phase_state,
            "confidence": phase_confidence,
            "retrieval_entropy": normalized_entropy,
        }

        diagnostics.update(
            regularization_diagnostics
        )

        return (
            fused_history,
            auxiliary_loss,
            diagnostics,
        )


# ============================================================
# Forecasting Host
# ============================================================


class ForecastHostBlock(nn.Module):
    """Residual forecasting MLP block."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float,
    ) -> None:
        super().__init__()

        self.norm = nn.LayerNorm(
            d_model
        )

        self.ffn = nn.Sequential(
            nn.Linear(
                d_model,
                d_ff,
            ),
            nn.GELU(),
            nn.Dropout(
                dropout
            ),
            nn.Linear(
                d_ff,
                d_model,
            ),
            nn.Dropout(
                dropout
            ),
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        return (
            x
            + self.ffn(
                self.norm(
                    x
                )
            )
        )


# ============================================================
# Complete PhaseOT Model
# ============================================================


class PhaseOT(nn.Module):
    """Phase-Superposition Optimal-Transport forecaster.

    This is a classical neural architecture inspired by the idea of
    maintaining multiple temporal-phase hypotheses before resolving them
    into a single phase-corrected representation.
    """

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        num_channels: int,
        cycle_len: int = 24,
        phase_radius: int = 3,
        latent_dim: int = 16,
        d_model: int = 128,
        d_ff: int = 256,
        e_layers: int = 2,
        sinkhorn_iterations: int = 8,
        sinkhorn_epsilon: float = 0.15,
        interaction_hidden: int = 32,
        channel_rank: int = 16,
        dropout: float = 0.1,
        use_revin: bool = True,
        revin_affine: bool = True,
        use_direct_skip: bool = True,
        use_phase_retrieval: bool = True,
        forecast_head_type: str = "mlp",
        forecast_head_n_heads: int = 4,
        entropy_weight: float = 0.0,
        smoothness_weight: float = 1e-3,
        monotonicity_weight: float = 1e-3,
        orthogonality_weight: float = 1e-4,
        phase_resolution_mode: str = "full_phaseot",
    ) -> None:
        super().__init__()

        self.phase_resolution_mode = normalize_phase_resolution_mode(
            phase_resolution_mode
        )

        if self.phase_resolution_mode == "no_phaseot":
            use_phase_retrieval = False

        if seq_len <= 0:
            raise ValueError(
                "seq_len must be positive."
            )

        if pred_len <= 0:
            raise ValueError(
                "pred_len must be positive."
            )

        if num_channels <= 0:
            raise ValueError(
                "num_channels must be positive."
            )

        self.seq_len = int(
            seq_len
        )

        self.pred_len = int(
            pred_len
        )

        self.num_channels = int(
            num_channels
        )

        self.cycle_len = int(
            cycle_len
        )

        self.use_revin = bool(
            use_revin
        )

        self.use_direct_skip = bool(
            use_direct_skip
        )

        self.use_phase_retrieval = bool(
            use_phase_retrieval
        )

        if (
            self.use_phase_retrieval
            and self.phase_resolution_mode == "no_phaseot"
        ):
            raise ValueError(
                "no_phaseot cannot enable phase retrieval."
            )

        # ----------------------------------------------------
        # Reversible normalization
        # ----------------------------------------------------

        self.revin = RevIN(
            num_features=self.num_channels,
            affine=revin_affine,
        )

        # ----------------------------------------------------
        # Phase-superposition retriever
        # ----------------------------------------------------

        if self.use_phase_retrieval:
            retriever_radius = (
                0
                if self.phase_resolution_mode == "fixed_phase"
                else phase_radius
            )

            self.retriever = PhaseRetriever(
                seq_len=self.seq_len,
                num_channels=self.num_channels,
                cycle_len=cycle_len,
                phase_radius=retriever_radius,
                latent_dim=latent_dim,
                sinkhorn_iterations=sinkhorn_iterations,
                sinkhorn_epsilon=sinkhorn_epsilon,
                interaction_hidden=interaction_hidden,
                channel_rank=channel_rank,
                dropout=dropout,
                entropy_weight=entropy_weight,
                smoothness_weight=smoothness_weight,
                monotonicity_weight=monotonicity_weight,
                orthogonality_weight=orthogonality_weight,
                phase_resolution_mode=self.phase_resolution_mode,
            )
        else:
            self.retriever = None

        # ----------------------------------------------------
        # Host forecasting model (pluggable head)
        # ----------------------------------------------------

        from models.forecast_heads import build_forecast_head

        self.forecast_head_type = str(forecast_head_type)
        self.forecast_head = build_forecast_head(
            head_type=self.forecast_head_type,
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            num_channels=self.num_channels,
            d_model=d_model,
            d_ff=d_ff,
            e_layers=e_layers,
            dropout=dropout,
            n_heads=forecast_head_n_heads,
        )

        # ----------------------------------------------------
        # Optional direct forecast residual
        # ----------------------------------------------------

        if self.use_direct_skip:
            self.direct_forecast = nn.Linear(
                self.seq_len,
                self.pred_len,
            )

            self.direct_gate = nn.Parameter(
                torch.tensor(
                    -2.0
                )
            )

        else:
            self.register_module(
                "direct_forecast",
                None,
            )

            self.register_parameter(
                "direct_gate",
                None,
            )

    def validate_inputs(
        self,
        x: torch.Tensor,
        masks: Optional[
            torch.Tensor
        ],
    ) -> Optional[
        torch.Tensor
    ]:
        """Validate model inputs."""

        if x.ndim != 3:
            raise ValueError(
                "Expected x [B,T,C], "
                f"received {tuple(x.shape)}."
            )

        _, time_steps, channels = x.shape

        if time_steps != self.seq_len:
            raise ValueError(
                f"Expected seq_len={self.seq_len}, "
                f"received T={time_steps}."
            )

        if channels != self.num_channels:
            raise ValueError(
                f"Expected num_channels={self.num_channels}, "
                f"received C={channels}."
            )

        if not torch.is_floating_point(
            x
        ):
            raise TypeError(
                "Input x must be floating point."
            )

        if masks is None:
            return None

        if masks.shape != x.shape:
            raise ValueError(
                "masks must match x shape. "
                f"x={tuple(x.shape)}, "
                f"masks={tuple(masks.shape)}."
            )

        return masks.to(
            device=x.device,
            dtype=torch.bool,
        )

    def forward_features(
        self,
        x: torch.Tensor,
        masks: Optional[
            torch.Tensor
        ] = None,
        cycle_index: Optional[
            torch.Tensor
        ] = None,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        Dict[
            str,
            torch.Tensor,
        ],
    ]:
        """Return prediction, auxiliary loss, and diagnostics."""

        masks = self.validate_inputs(
            x,
            masks,
        )

        # ----------------------------------------------------
        # Normalize
        # ----------------------------------------------------

        if self.use_revin:
            (
                normalized_x,
                normalization_state,
            ) = self.revin.normalize(
                x,
                masks,
            )

        else:
            normalization_state = None

            normalized_x = (
                x
                if masks is None
                else x
                * masks.to(
                    dtype=x.dtype
                )
            )

        # ----------------------------------------------------
        # Phase-superposition retrieval
        # ----------------------------------------------------

        if self.use_phase_retrieval:
            (
                fused_history,
                auxiliary_loss,
                diagnostics,
            ) = self.retriever(
                x=normalized_x,
                cycle_index=cycle_index,
                masks=masks,
            )
        else:
            fused_history = normalized_x
            auxiliary_loss = torch.zeros(
                (),
                device=x.device,
                dtype=x.dtype,
            )
            diagnostics = {}

        # ----------------------------------------------------
        # Host forecasting model
        # ----------------------------------------------------

        prediction = self.forecast_head(fused_history)

        # ----------------------------------------------------
        # Direct forecasting residual
        # ----------------------------------------------------

        if self.use_direct_skip:
            direct_prediction = (
                self.direct_forecast(
                    normalized_x.transpose(
                        1,
                        2,
                    )
                )
                .transpose(
                    1,
                    2,
                )
            )

            direct_weight = torch.sigmoid(
                self.direct_gate
            )

            prediction = (
                prediction
                + direct_weight
                * direct_prediction
            )

        # ----------------------------------------------------
        # Denormalize
        # ----------------------------------------------------

        if self.use_revin:
            prediction = (
                self.revin.denormalize(
                    prediction,
                    normalization_state,
                )
            )

        return (
            prediction,
            auxiliary_loss,
            diagnostics,
        )

    def forward(
        self,
        x: torch.Tensor,
        masks: Optional[
            torch.Tensor
        ] = None,
        is_training: bool = False,
        target: Optional[
            torch.Tensor
        ] = None,
        cycle_index: Optional[
            torch.Tensor
        ] = None,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
    ]:
        """Benchmark-compatible forward method."""

        del is_training, target

        (
            prediction,
            auxiliary_loss,
            _,
        ) = self.forward_features(
            x=x,
            masks=masks,
            cycle_index=cycle_index,
        )

        return (
            prediction,
            auxiliary_loss,
        )


# Backward-compatible alias for old imports.
CycOT = PhaseOT


# ============================================================
# Repository-Compatible Wrapper
# ============================================================


class Model(PhaseOT):
    """Configuration-compatible PhaseOT wrapper."""

    def __init__(
        self,
        configs,
    ) -> None:
        super().__init__(
            seq_len=int(
                configs.seq_len
            ),

            pred_len=int(
                configs.pred_len
            ),

            num_channels=int(
                configs.enc_in
            ),

            cycle_len=int(
                getattr(
                    configs,
                    "cycle_len",
                    getattr(
                        configs,
                        "cycle",
                        24,
                    ),
                )
                or 24
            ),

            phase_radius=int(
                getattr(
                    configs,
                    "phase_radius",
                    3,
                )
            ),

            latent_dim=int(
                getattr(
                    configs,
                    "transport_latent_dim",
                    16,
                )
            ),

            d_model=int(
                getattr(
                    configs,
                    "d_model",
                    128,
                )
            ),

            d_ff=int(
                getattr(
                    configs,
                    "d_ff",
                    256,
                )
            ),

            e_layers=int(
                getattr(
                    configs,
                    "e_layers",
                    2,
                )
            ),

            sinkhorn_iterations=int(
                getattr(
                    configs,
                    "sinkhorn_iterations",
                    8,
                )
            ),

            sinkhorn_epsilon=float(
                getattr(
                    configs,
                    "sinkhorn_epsilon",
                    0.15,
                )
            ),

            interaction_hidden=int(
                getattr(
                    configs,
                    "interaction_hidden",
                    32,
                )
            ),

            channel_rank=int(
                getattr(
                    configs,
                    "channel_rank",
                    16,
                )
            ),

            dropout=float(
                getattr(
                    configs,
                    "dropout",
                    0.1,
                )
            ),

            use_revin=as_bool(
                getattr(
                    configs,
                    "use_revin",
                    1,
                )
            ),

            revin_affine=as_bool(
                getattr(
                    configs,
                    "revin_affine",
                    1,
                )
            ),

            use_direct_skip=as_bool(
                getattr(
                    configs,
                    "use_direct_skip",
                    1,
                )
            ),

            use_phase_retrieval=as_bool(
                getattr(
                    configs,
                    "use_phase_retrieval",
                    1,
                )
            ),

            entropy_weight=float(
                getattr(
                    configs,
                    "transport_entropy_weight",
                    0.0,
                )
            ),

            smoothness_weight=float(
                getattr(
                    configs,
                    "transport_smoothness_weight",
                    1e-3,
                )
            ),

            monotonicity_weight=float(
                getattr(
                    configs,
                    "transport_monotonicity_weight",
                    1e-3,
                )
            ),

            orthogonality_weight=float(
                getattr(
                    configs,
                    "transport_orthogonality_weight",
                    1e-4,
                )
            ),

            forecast_head_type=str(
                getattr(
                    configs,
                    "forecast_head_type",
                    "mlp",
                )
            ),

            forecast_head_n_heads=int(
                getattr(
                    configs,
                    "forecast_head_n_heads",
                    4,
                )
            ),

            phase_resolution_mode=str(
                getattr(
                    configs,
                    "phase_resolution_mode",
                    "full_phaseot",
                )
            ),
        )


@dataclass
class ExampleConfig:
    seq_len: int = 96
    pred_len: int = 24
    enc_in: int = 7

    cycle_len: int = 24
    phase_radius: int = 3
    transport_latent_dim: int = 8

    d_model: int = 64
    d_ff: int = 128
    e_layers: int = 2

    sinkhorn_iterations: int = 8
    sinkhorn_epsilon: float = 0.15

    interaction_hidden: int = 32
    channel_rank: int = 4

    dropout: float = 0.1

    use_revin: int = 1
    revin_affine: int = 1
    use_direct_skip: int = 1

    transport_entropy_weight: float = 0.0
    transport_smoothness_weight: float = 1e-3
    transport_monotonicity_weight: float = 1e-3
    transport_orthogonality_weight: float = 1e-4
