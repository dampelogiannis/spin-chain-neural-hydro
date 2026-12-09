"""Channel-scaled Sobolev H^1 + flux rollout loss, conservation drift, and reference baselines."""

from __future__ import annotations
import torch
import torch.nn as nn


def periodic_spatial_gradient(u: torch.Tensor, dx: float) -> torch.Tensor:
    """Periodic forward difference (u_{i+1} - u_i) / dx along the last axis."""
    return (torch.roll(u, shifts=-1, dims=-1) - u) / dx


def conservation_drift(u_pred: torch.Tensor, u_ref: torch.Tensor) -> torch.Tensor:
    """Worst-case absolute drift max_{b,k,c} |<u_pred(t_k)>_x - <u_ref>_x|."""
    return torch.max(torch.abs(u_pred.mean(dim=-1) - u_ref.mean(dim=-1).unsqueeze(1)))


def ensemble_noise_floor(replica_trajectories: torch.Tensor) -> torch.Tensor:
    """
    Unbiased per-channel Monte Carlo variance Var(u_bar - u_inf) = Var(u_r) / R from R replicas,
    for replica_trajectories of shape (N, R, T, 2, Nx).
    """
    num_replicas = replica_trajectories.shape[1]
    if num_replicas < 2:
        raise ValueError("Need at least 2 replicas to estimate the noise floor.")
    var_single = replica_trajectories.double().var(dim=1, unbiased=True)
    return (var_single / num_replicas).mean(dim=(0, 1, 3)).float()


def single_replica_noise_floor(replica_trajectories: torch.Tensor) -> torch.Tensor:
    """
    Unbiased per-channel variance Var(u_r) of a single replica around the infinite-ensemble mean,
    for replica_trajectories of shape (N, R, T, 2, Nx) with R >= 2.
    """
    num_replicas = replica_trajectories.shape[1]
    if num_replicas < 2:
        raise ValueError("Need at least 2 replicas to estimate single-replica variance.")
    var_single = replica_trajectories.double().var(dim=1, unbiased=True)
    return var_single.mean(dim=(0, 1, 3)).float()


def cross_replica_target_noise_floor(replica_trajectories: torch.Tensor) -> torch.Tensor:
    """
    Exact irreducible target MSE lower bound Var(u^(-r) - mu) = Var(u_r) / (R - 1) when scoring
    forecasts initialized from replica r against the leave-one-out mean of the remaining R-1
    independent replicas. Equals Var(u_r) for R = 2.
    """
    num_replicas = replica_trajectories.shape[1]
    if num_replicas < 2:
        raise ValueError("Need at least 2 replicas to estimate cross-replica noise floor.")
    var_single = replica_trajectories.double().var(dim=1, unbiased=True)
    return (var_single / (num_replicas - 1)).mean(dim=(0, 1, 3)).float()


def leave_one_out_replica_targets(replicas: torch.Tensor) -> torch.Tensor:
    """
    For `replicas` of shape (N, R, ...), return leave-one-out target tensor of the same shape
    where entry [:, r] is the mean over all replicas r' != r.
    """
    if replicas.ndim < 2:
        raise ValueError(f"Expected at least 2 dimensions (N, R, ...), got {tuple(replicas.shape)}.")
    num_replicas = replicas.shape[1]
    if num_replicas < 2:
        raise ValueError("Need at least 2 replicas for leave-one-out targets.")
    total = replicas.sum(dim=1, keepdim=True)
    return (total - replicas) / float(num_replicas - 1)


def persistence_mse(history: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Per-channel MSE of the trivial persistence forecast u(t + k dt) = u(t)."""
    pred = history[:, -1:].expand_as(targets)
    return ((pred - targets) ** 2).mean(dim=(0, 1, 3))


class SobolevRolloutLoss(nn.Module):
    """
    Channel-normalized Sobolev H^1 rollout loss with optional direct flux supervision:
        L = ||(u - u*) / sigma_u||_2^2
          + grad_weight * ||d_x(u - u*) / sigma_u||_2^2
          + flux_weight * ||(j - j*) / sigma_j||_2^2.
    Returned diagnostics ('mse', 'mse_mz', 'mse_e', 'grad_mse', 'flux_mse') are always in raw
    physical units so they remain directly comparable across runs and against `noise_floor`.
    """

    def __init__(
        self,
        dx: float = 2.0,
        grad_weight: float = 0.2,
        flux_weight: float = 0.0,
        channel_scale: torch.Tensor | None = None,
        flux_scale: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if dx <= 0.0:
            raise ValueError(f"Grid spacing dx must be positive, got dx={dx}.")
        if grad_weight < 0.0 or flux_weight < 0.0:
            raise ValueError("Loss weights must be non-negative.")
        self.dx = float(dx)
        self.grad_weight = float(grad_weight)
        self.flux_weight = float(flux_weight)

        u_scale = torch.ones(2) if channel_scale is None else torch.clamp(channel_scale.float().view(2), min=1e-6)
        j_scale = torch.ones(2) if flux_scale is None else torch.clamp(flux_scale.float().view(2), min=1e-6)
        self.register_buffer("u_scale", u_scale)
        self.register_buffer("j_scale", j_scale)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        pred_flux: torch.Tensor | None = None,
        target_flux: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        if pred.shape != target.shape:
            raise ValueError(f"Shape mismatch: pred {tuple(pred.shape)} vs target {tuple(target.shape)}.")

        diff = pred - target
        per_ch_mse = (diff ** 2).mean(dim=(0, 1, 3))
        raw_mse = per_ch_mse.mean()

        u_inv2 = (1.0 / (self.u_scale ** 2)).to(dtype=pred.dtype)
        total = (per_ch_mse * u_inv2).mean()

        if self.grad_weight > 0.0:
            grad_diff = periodic_spatial_gradient(pred, self.dx) - periodic_spatial_gradient(target, self.dx)
            per_ch_grad = (grad_diff ** 2).mean(dim=(0, 1, 3))
            raw_grad = per_ch_grad.mean()
            total = total + self.grad_weight * (per_ch_grad * u_inv2).mean()
        else:
            raw_grad = torch.zeros_like(raw_mse)

        if self.flux_weight > 0.0 and pred_flux is not None and target_flux is not None:
            j_diff = pred_flux - target_flux
            per_ch_flux = (j_diff ** 2).mean(dim=(0, 1, 3))
            raw_flux = per_ch_flux.mean()
            j_inv2 = (1.0 / (self.j_scale ** 2)).to(dtype=pred.dtype)
            total = total + self.flux_weight * (per_ch_flux * j_inv2).mean()
        else:
            raw_flux = torch.zeros_like(raw_mse)

        metrics = {
            "loss": float(total.detach().item()),
            "mse": float(raw_mse.detach().item()),
            "mse_mz": float(per_ch_mse[0].detach().item()),
            "mse_e": float(per_ch_mse[1].detach().item()),
            "grad_mse": float(raw_grad.detach().item()),
            "flux_mse": float(raw_flux.detach().item()),
        }
        return total, metrics
