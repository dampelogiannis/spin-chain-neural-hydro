"""
Inhomogeneous Local Gibbs profile generators, spatial block coarse-graining,
and PyTorch Dataset for macroscopic hydrodynamic trajectories.
"""

from __future__ import annotations
import math
import torch
from torch.utils.data import Dataset


def coarse_grain_trajectory(hydro_traj: torch.Tensor, block_size: int = 2) -> torch.Tensor:
    """
    Spatially block-average hydrodynamic fields [m^z, e] over adjacent blocks of size `block_size`.
    Preserves exact spatial mean: mean_X u_coarse(X, t) == mean_i u_micro(i, t).

    Args:
        hydro_traj: Tensor of shape (T, 2, L)
        block_size: Number of microscopic sites per macroscopic cell

    Returns:
        Coarse-grained tensor of shape (T, 2, L // block_size)
    """
    if hydro_traj.ndim != 3 or hydro_traj.shape[1] != 2:
        raise ValueError(f"Expected shape (T, 2, L), got {tuple(hydro_traj.shape)}.")
    t_steps, channels, length = hydro_traj.shape
    if length % block_size != 0:
        raise ValueError(f"Lattice size L={length} must be divisible by block_size={block_size}.")

    nx = length // block_size
    return hydro_traj.reshape(t_steps, channels, nx, block_size).mean(dim=-1)


def sample_inhomogeneous_profiles(
    length: int,
    kind: str,
    generator: torch.Generator,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Generate smooth, strictly 2*pi-periodic profiles (beta_i, B_i) on a ring of size L
    for preparing large-amplitude inhomogeneous Local Gibbs initial states.

    Args:
        length: Microscopic lattice size L
        kind: One of 'fourier', 'domain_wall', or 'pulse'
        generator: PyTorch RNG for reproducibility

    Returns:
        beta_profile: Tensor of shape (L,) with beta_i >= 0.15
        field_profile: Tensor of shape (L,)
    """
    theta = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / length), length, device=device, dtype=dtype)

    def _rand_uniform(low: float, high: float) -> float:
        return low + (high - low) * torch.rand((), generator=generator).item()

    if kind == "fourier":
        beta_mid = _rand_uniform(0.6, 1.8)
        max_amp = min(beta_mid - 0.15, 0.9)
        beta_amp = _rand_uniform(0.15, max_amp)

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
        b0 = _rand_uniform(-1.0, 1.0)
        b_amp = _rand_uniform(0.6, 2.2)
        field_profile = b0 + b_amp * wave_h

    elif kind == "domain_wall":
        # Smooth, exact 2*pi-periodic opposing thermodynamic reservoirs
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
        # 1 or 2 localized circular-Gaussian pulses on a homogeneous background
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
    Slices macroscopic trajectories of shape (N_traj, T, 2, Nx) into training windows:
        - history: (M, 2, Nx)   past/current states [u(t - (M-1)*dt), ..., u(t)]
        - targets: (K, 2, Nx)   future states       [u(t + dt), ..., u(t + K*dt)]
        - delta:   scalar ()    XXZ anisotropy parameter
    """

    def __init__(
        self,
        trajectories: torch.Tensor,
        deltas: torch.Tensor,
        history_steps: int = 1,
        rollout_steps: int = 8,
    ) -> None:
        if trajectories.ndim != 4 or trajectories.shape[2] != 2:
            raise ValueError(f"Expected trajectories of shape (N, T, 2, Nx), got {tuple(trajectories.shape)}.")
        n_traj, t_steps, _, _ = trajectories.shape
        if deltas.shape != (n_traj,):
            raise ValueError(f"Expected deltas of shape ({n_traj},), got {tuple(deltas.shape)}.")

        self.trajectories = trajectories.float()
        self.deltas = deltas.float()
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

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        traj_idx = idx // self.windows_per_traj
        w_idx = idx % self.windows_per_traj

        t0 = w_idx + self.history_steps - 1
        traj = self.trajectories[traj_idx]

        history = traj[t0 - self.history_steps + 1 : t0 + 1]
        targets = traj[t0 + 1 : t0 + 1 + self.rollout_steps]
        delta = self.deltas[traj_idx]
        return history, targets, delta