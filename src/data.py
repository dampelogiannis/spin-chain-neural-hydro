"""Inhomogeneous local Gibbs profile generators, spatial coarse-graining, and trajectory dataset."""

from __future__ import annotations
import math
import torch
from torch.utils.data import Dataset


def coarse_grain_trajectory(hydro_traj: torch.Tensor, block_size: int = 2) -> torch.Tensor:
    """Block-average [m^z, e] from (T, 2, L) to (T, 2, L // block_size), preserving spatial means."""
    if hydro_traj.ndim != 3 or hydro_traj.shape[1] != 2:
        raise ValueError(f"Expected shape (T, 2, L), got {tuple(hydro_traj.shape)}.")
    t_steps, channels, length = hydro_traj.shape
    if length % block_size != 0:
        raise ValueError(f"Lattice size L={length} must be divisible by block_size={block_size}.")
    return hydro_traj.reshape(t_steps, channels, length // block_size, block_size).mean(dim=-1)


def coarse_grain_flux(flux_traj: torch.Tensor, block_size: int = 2) -> torch.Tensor:
    """Extract inter-block boundary currents J_{b(I+1)-1/2} from (T, 2, L) to (T, 2, L // block_size)."""
    if flux_traj.ndim != 3 or flux_traj.shape[1] != 2:
        raise ValueError(f"Expected shape (T, 2, L), got {tuple(flux_traj.shape)}.")
    if flux_traj.shape[2] % block_size != 0:
        raise ValueError(f"Lattice size L={flux_traj.shape[2]} must be divisible by block_size={block_size}.")
    return flux_traj[:, :, block_size - 1 :: block_size].contiguous()


def sample_inhomogeneous_profiles(
    length: int,
    kind: str,
    generator: torch.Generator,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate smooth 2pi-periodic (beta_i, B_i) profiles ('fourier', 'domain_wall', or 'pulse')."""
    theta = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / length), length, device=device, dtype=dtype)

    def _rand_uniform(low: float, high: float) -> float:
        return low + (high - low) * torch.rand((), generator=generator).item()

    if kind == "fourier":
        beta_mid = _rand_uniform(0.6, 1.8)
        beta_amp = _rand_uniform(0.15, min(beta_mid - 0.15, 0.9))

        wave_b = torch.zeros_like(theta)
        wave_h = torch.zeros_like(theta)
        for mode in (1, 2, 3):
            phi1 = _rand_uniform(0.0, 2.0 * math.pi)
            phi2 = _rand_uniform(0.0, 2.0 * math.pi)
            c1 = _rand_uniform(-1.0, 1.0) / mode
            c2 = _rand_uniform(-1.0, 1.0) / mode
            wave_b = wave_b + c1 * torch.cos(mode * theta - phi1)
            wave_h = wave_h + c2 * torch.cos(mode * theta - phi2)

        wave_b = wave_b / torch.clamp(torch.max(torch.abs(wave_b)), min=1e-6)
        wave_h = wave_h / torch.clamp(torch.max(torch.abs(wave_h)), min=1e-6)

        beta_profile = beta_mid + beta_amp * wave_b
        field_profile = _rand_uniform(-1.0, 1.0) + _rand_uniform(0.6, 2.2) * wave_h

    elif kind == "domain_wall":
        phi_b = _rand_uniform(0.0, 2.0 * math.pi)
        phi_h = phi_b + _rand_uniform(-0.6, 0.6)
        width = _rand_uniform(0.18, 0.40)
        offset = _rand_uniform(-0.35, 0.35)

        mask_b = torch.tanh((torch.cos(theta - phi_b) - offset) / width)
        mask_h = torch.tanh((torch.cos(theta - phi_h) - offset) / width)

        beta_low = _rand_uniform(0.25, 0.9)
        beta_high = _rand_uniform(1.1, 2.3)
        beta_profile = 0.5 * (beta_low + beta_high) + 0.5 * (beta_high - beta_low) * mask_b

        b_left = _rand_uniform(-2.2, -0.4)
        b_right = _rand_uniform(0.4, 2.2)
        if _rand_uniform(0.0, 1.0) < 0.5:
            b_left, b_right = b_right, b_left
        field_profile = 0.5 * (b_left + b_right) + 0.5 * (b_right - b_left) * mask_h

    elif kind == "pulse":
        beta0 = _rand_uniform(0.5, 1.8)
        b0 = _rand_uniform(-0.8, 0.8)
        beta_profile = torch.full_like(theta, beta0)
        field_profile = torch.full_like(theta, b0)

        num_pulses = 1 if _rand_uniform(0.0, 1.0) < 0.6 else 2
        for _ in range(num_pulses):
            center = _rand_uniform(0.0, 2.0 * math.pi)
            sigma = _rand_uniform(0.20, 0.45)
            bump = torch.exp((torch.cos(theta - center) - 1.0) / (sigma * sigma))

            dbeta = _rand_uniform(-0.3 * beta0, 0.9)
            db = _rand_uniform(-2.2, 2.2)
            if abs(db) < 0.5:
                db = math.copysign(1.2, db)
            beta_profile = torch.clamp(beta_profile + dbeta * bump, min=0.15)
            field_profile = field_profile + db * bump
    else:
        raise ValueError(f"Unknown profile kind '{kind}'.")

    return beta_profile, field_profile


class HydroTrajectoryDataset(Dataset):
    """
    Slices (N, T, 2, Nx) trajectories (and optional (N, T-1, 2, Nx) step-averaged fluxes) into
    training windows of (history, targets, delta) or (history, targets, target_fluxes, delta).
    """

    def __init__(
        self,
        trajectories: torch.Tensor,
        deltas: torch.Tensor,
        history_steps: int = 1,
        rollout_steps: int = 8,
        fluxes: torch.Tensor | None = None,
    ) -> None:
        if trajectories.ndim != 4 or trajectories.shape[2] != 2:
            raise ValueError(f"Expected trajectories of shape (N, T, 2, Nx), got {tuple(trajectories.shape)}.")
        n_traj, t_steps, _, nx = trajectories.shape
        if deltas.shape != (n_traj,):
            raise ValueError(f"Expected deltas of shape ({n_traj},), got {tuple(deltas.shape)}.")
        if fluxes is not None and fluxes.shape != (n_traj, t_steps - 1, 2, nx):
            raise ValueError(f"Expected fluxes of shape {(n_traj, t_steps - 1, 2, nx)}, got {tuple(fluxes.shape)}.")

        self.trajectories = trajectories.float()
        self.deltas = deltas.float()
        self.fluxes = fluxes.float() if fluxes is not None else None
        self.history_steps = history_steps
        self.rollout_steps = rollout_steps

        self.windows_per_traj = t_steps - history_steps - rollout_steps + 1
        if self.windows_per_traj <= 0:
            raise ValueError(
                f"Trajectory length T={t_steps} is too short for "
                f"history_steps={history_steps} + rollout_steps={rollout_steps}."
            )

    def __len__(self) -> int:
        return self.trajectories.shape[0] * self.windows_per_traj

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
        traj_idx = idx // self.windows_per_traj
        t0 = (idx % self.windows_per_traj) + self.history_steps - 1
        traj = self.trajectories[traj_idx]
        history = traj[t0 - self.history_steps + 1 : t0 + 1]
        targets = traj[t0 + 1 : t0 + 1 + self.rollout_steps]
        if self.fluxes is not None:
            flux_targets = self.fluxes[traj_idx, t0 : t0 + self.rollout_steps]
            return history, targets, flux_targets, self.deltas[traj_idx]
        return history, targets, self.deltas[traj_idx]
