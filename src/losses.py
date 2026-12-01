"""
Multi-step autoregressive Sobolev H^1 rollout loss and conservation diagnostics.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


def periodic_spatial_gradient(u: torch.Tensor, dx: float) -> torch.Tensor:
    """
    discrete periodic forward difference (u_{i+1} - u_i) / dx along the last axis.
    Matches the staggered finite-volume grid geometry of FluxFormFNO1D.
    """
    return (torch.roll(u, shifts=-1, dims=-1) - u) / dx


def conservation_drift(u_pred: torch.Tensor, u_ref: torch.Tensor) -> torch.Tensor:
    """
    Compute worst-case absolute drift in spatially averaged conserved densities [m^z, e]
    across batch, rollout horizon, and channels:
        max_{b, k, c} |<u_pred(x, t_k)>_x - <u_ref(x, t_0)>_x|

    Args:
        u_pred: Predicted trajectory of shape (B, K, 2, Nx)
        u_ref:  Initial reference state u(t_0) of shape (B, 2, Nx)
    Returns:
        Scalar tensor giving maximum conservation drift.
    """
    pred_means = u_pred.mean(dim=-1)             # (B, K, 2)
    ref_means = u_ref.mean(dim=-1).unsqueeze(1)  # (B, 1, 2)
    return torch.max(torch.abs(pred_means - ref_means))


class SobolevRolloutLoss(nn.Module):
    """
    Discrete Sobolev H^1 loss averaged over a K-step autoregressive rollout:
        L = ||u_pred - u_true||_{L^2}^2 + grad_weight * ||d_x u_pred - d_x u_true||_{L^2}^2

    Using a moderate `grad_weight` (~0.2) sharpens nonlinear domain walls and pulses
    without overfitting finite-ensemble Monte Carlo shot noise at high wavenumbers.
    """

    def __init__(self, dx: float = 2.0, grad_weight: float = 0.2) -> None:
        super().__init__()
        if dx <= 0.0:
            raise ValueError(f"Grid spacing dx must be positive, got dx={dx}.")
        if grad_weight < 0.0:
            raise ValueError(f"grad_weight must be non-negative, got {grad_weight}.")
        self.dx = float(dx)
        self.grad_weight = float(grad_weight)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        Args:
            pred:   Predicted rollout tensor of shape (B, K, 2, Nx)
            target: Ground-truth rollout tensor of shape (B, K, 2, Nx)

        Returns:
            total_loss: Differentiable scalar tensor
            metrics:    Detached scalar diagnostics ('loss', 'mse', 'grad_mse')
        """
        if pred.shape != target.shape:
            raise ValueError(f"Shape mismatch: pred {tuple(pred.shape)} vs target {tuple(target.shape)}.")

        mse = F.mse_loss(pred, target)
        if self.grad_weight > 0.0:
            pred_dx = periodic_spatial_gradient(pred, self.dx)
            target_dx = periodic_spatial_gradient(target, self.dx)
            grad_mse = F.mse_loss(pred_dx, target_dx)
            total = mse + self.grad_weight * grad_mse
        else:
            grad_mse = torch.zeros_like(mse)
            total = mse

        metrics = {
            "loss": float(total.detach().item()),
            "mse": float(mse.detach().item()),
            "grad_mse": float(grad_mse.detach().item()),
        }
        return total, metrics