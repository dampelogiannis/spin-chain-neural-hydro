"""
Symplectic integrator and even-odd Heat-Bath Gibbs sampler for the periodic 1D classical XXZ chain.

H = -sum_i (S_i^x S_{i+1}^x + S_i^y S_{i+1}^y + delta * S_i^z S_{i+1}^z),   dS_i/dt = S_i x H_eff,i.
"""

from __future__ import annotations
import math
import torch

# 4th-order Forest-Ruth / Yoshida splitting weights
_CBRT2 = 2.0 ** (1.0 / 3.0)
_YOSHIDA_W1 = 1.0 / (2.0 - _CBRT2)
_YOSHIDA_W0 = -_CBRT2 / (2.0 - _CBRT2)


def _rodrigues_rotate(spins: torch.Tensor, field: torch.Tensor, dt: float) -> torch.Tensor:
    """Exact rotation for dS/dt = S x H with constant H; preserves ||S|| and S . H."""
    norm = torch.linalg.norm(field, dim=-1, keepdim=True)
    axis = field / torch.clamp(norm, min=1e-15)

    theta = norm * dt
    cos_t = torch.cos(theta)
    sin_t = torch.sin(theta)

    cross = torch.cross(spins, axis, dim=-1)
    dot = torch.sum(spins * axis, dim=-1, keepdim=True)
    return spins * cos_t + cross * sin_t + axis * dot * (1.0 - cos_t)


def _effective_field_from_neighbors(
    left_spins: torch.Tensor,
    right_spins: torch.Tensor,
    delta: float | torch.Tensor,
) -> torch.Tensor:
    neighbor_sum = left_spins + right_spins
    anisotropy = torch.ones_like(neighbor_sum)
    anisotropy[..., 2] = delta
    return neighbor_sum * anisotropy


def _sublattice_step(
    spins: torch.Tensor,
    delta: float | torch.Tensor,
    dt: float,
    parity: int,
) -> torch.Tensor:
    out = spins.clone()
    s_even = out[:, 0::2, :]
    s_odd = out[:, 1::2, :]

    if parity == 0:
        h_eff = _effective_field_from_neighbors(torch.roll(s_odd, shifts=1, dims=1), s_odd, delta)
        out[:, 0::2, :] = _rodrigues_rotate(s_even, h_eff, dt)
    else:
        h_eff = _effective_field_from_neighbors(s_even, torch.roll(s_even, shifts=-1, dims=1), delta)
        out[:, 1::2, :] = _rodrigues_rotate(s_odd, h_eff, dt)
    return out


def strang_step(spins: torch.Tensor, delta: float | torch.Tensor, dt: float) -> torch.Tensor:
    """2nd-order symmetric Strang sublattice splitting step."""
    spins = _sublattice_step(spins, delta, 0.5 * dt, parity=0)
    spins = _sublattice_step(spins, delta, dt, parity=1)
    spins = _sublattice_step(spins, delta, 0.5 * dt, parity=0)
    return spins


def yoshida4_step(spins: torch.Tensor, delta: float | torch.Tensor, dt: float) -> torch.Tensor:
    """4th-order Yoshida symplectic step (exact H and ||S||=1, O(dt^4) M^z)."""
    spins = strang_step(spins, delta, _YOSHIDA_W1 * dt)
    spins = strang_step(spins, delta, _YOSHIDA_W0 * dt)
    spins = strang_step(spins, delta, _YOSHIDA_W1 * dt)
    return spins


def compute_energy_density(spins: torch.Tensor, delta: float | torch.Tensor) -> torch.Tensor:
    """Site-symmetric energy density e_i = (h_{i-1} + h_i) / 2, shape (B, L), summing to H."""
    s_next = torch.roll(spins, shifts=-1, dims=1)
    bond_energy = -(
        spins[..., 0] * s_next[..., 0]
        + spins[..., 1] * s_next[..., 1]
        + delta * spins[..., 2] * s_next[..., 2]
    )
    return 0.5 * (bond_energy + torch.roll(bond_energy, shifts=1, dims=1))


def compute_spin_current(spins: torch.Tensor) -> torch.Tensor:
    """Bond z-spin current J^z_{i+1/2} = S_i^y S_{i+1}^x - S_i^x S_{i+1}^y, shape (B, L)."""
    s_next = torch.roll(spins, shifts=-1, dims=1)
    return spins[..., 1] * s_next[..., 0] - spins[..., 0] * s_next[..., 1]


def compute_energy_current(spins: torch.Tensor, delta: float | torch.Tensor) -> torch.Tensor:
    """
    Bond energy current J^E_{i+1/2} = (T_i + T_{i+1}) / 2 for site-symmetric e_i = (h_{i-1} + h_i) / 2,
    where T_i = S_i . ((D S_{i+1}) x (D S_{i-1})) and D = diag(1, 1, delta). Satisfies de_i/dt = -div J^E.
    """
    aniso = torch.ones_like(spins)
    aniso[..., 2] = delta
    ds = spins * aniso
    ds_prev = torch.roll(ds, shifts=1, dims=1)
    ds_next = torch.roll(ds, shifts=-1, dims=1)
    triple = torch.sum(spins * torch.cross(ds_next, ds_prev, dim=-1), dim=-1)
    return 0.5 * (triple + torch.roll(triple, shifts=-1, dims=1))


def compute_currents(spins: torch.Tensor, delta: float | torch.Tensor) -> torch.Tensor:
    """Microscopic bond currents [J^z_{i+1/2}, J^E_{i+1/2}] of shape (B, 2, L)."""
    return torch.stack([compute_spin_current(spins), compute_energy_current(spins, delta)], dim=1)


def evolve(
    initial_spins: torch.Tensor,
    delta: float,
    dt: float,
    steps_per_snapshot: int,
    num_snapshots: int,
    method: str = "yoshida4",
    num_replicas: int = 1,
    return_fluxes: bool = False,
) -> tuple[torch.Tensor, ...]:
    """
    Evolve (B, L, 3) unit spins (L even) and record ensemble-averaged [m^z, e].

    Returns (hydro_traj, final_spins), or (hydro_traj, flux_traj, final_spins) if return_fluxes is
    True, where flux_traj holds trapezoidal time-averaged bond currents [J^z, J^E] over each
    macroscopic step (shape (num_snapshots, 2, L) or (num_snapshots, num_replicas, 2, L)).
    """
    if initial_spins.ndim != 3 or initial_spins.shape[-1] != 3:
        raise ValueError(f"Expected shape (B, L, 3), got {tuple(initial_spins.shape)}.")
    num_chains, length, _ = initial_spins.shape
    if length % 2 != 0:
        raise ValueError(f"Lattice size L must be even for sublattice splitting, got L={length}.")
    if num_replicas < 1 or num_chains % num_replicas != 0:
        raise ValueError(f"num_chains={num_chains} must be divisible by num_replicas={num_replicas}.")

    step_fn = yoshida4_step if method == "yoshida4" else strang_step
    spins = initial_spins.clone()

    def _reduce_ensemble(fields: torch.Tensor) -> torch.Tensor:
        per_rep = fields.reshape(num_replicas, num_chains // num_replicas, 2, length).mean(dim=1)
        return per_rep[0] if num_replicas == 1 else per_rep

    def _record_state(s: torch.Tensor) -> torch.Tensor:
        return _reduce_ensemble(torch.stack([s[..., 2], compute_energy_density(s, delta)], dim=1))

    frames = [_record_state(spins)]
    flux_frames = []
    cur_now = _reduce_ensemble(compute_currents(spins, delta)) if return_fluxes else None

    for _ in range(num_snapshots):
        if return_fluxes:
            flux_acc = 0.5 * cur_now
            for m in range(steps_per_snapshot):
                spins = step_fn(spins, delta, dt)
                cur_now = _reduce_ensemble(compute_currents(spins, delta))
                flux_acc = flux_acc + (0.5 if m == steps_per_snapshot - 1 else 1.0) * cur_now
            flux_frames.append(flux_acc / steps_per_snapshot)
        else:
            for _ in range(steps_per_snapshot):
                spins = step_fn(spins, delta, dt)
        frames.append(_record_state(spins))

    hydro_traj = torch.stack(frames, dim=0)
    if return_fluxes:
        return hydro_traj, torch.stack(flux_frames, dim=0), spins
    return hydro_traj, spins


def _rand_like(t: torch.Tensor, generator: torch.Generator | None) -> torch.Tensor:
    if generator is None:
        return torch.rand_like(t)
    return torch.rand(t.shape, generator=generator, device=t.device, dtype=t.dtype)


def _sample_von_mises_fisher_s2(
    kappa_vec: torch.Tensor, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Overflow-safe exact sampler on S^2 for p(S) propto exp(kappa_vec . S)."""
    kappa = torch.linalg.norm(kappa_vec, dim=-1, keepdim=True)
    safe_kappa = torch.clamp(kappa, min=1e-12)
    u_axis = kappa_vec / safe_kappa

    # Inverse CDF for cos(theta) = z in [-1, 1]: z = 1 + ln(1 + V (exp(-2k) - 1)) / k
    v = _rand_like(kappa, generator)
    z_nonzero = 1.0 + torch.log1p(v * torch.expm1(-2.0 * safe_kappa)) / safe_kappa
    z = torch.clamp(torch.where(kappa > 1e-4, z_nonzero, 1.0 - 2.0 * v), -1.0, 1.0)

    sin_theta = torch.sqrt(torch.clamp(1.0 - z * z, min=0.0))
    phi = (2.0 * math.pi) * _rand_like(kappa, generator)

    ref_x = torch.zeros_like(u_axis)
    ref_x[..., 0] = 1.0
    ref_y = torch.zeros_like(u_axis)
    ref_y[..., 1] = 1.0
    ref = torch.where(torch.abs(u_axis[..., 0:1]) < 0.9, ref_x, ref_y)
    u_axis = torch.where(kappa > 1e-12, u_axis, ref_x)

    e1 = torch.cross(u_axis, ref, dim=-1)
    e1 = e1 / torch.clamp(torch.linalg.norm(e1, dim=-1, keepdim=True), min=1e-15)
    e2 = torch.cross(u_axis, e1, dim=-1)
    return z * u_axis + sin_theta * (torch.cos(phi) * e1 + torch.sin(phi) * e2)


def sample_local_gibbs(
    num_chains: int,
    beta_profile: torch.Tensor,
    field_profile: torch.Tensor,
    delta: float,
    num_sweeps: int = 400,
    initial_spins: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """
    Even-odd Heat-Bath sampler for P({S_i}) propto exp(-sum_i beta_i h_i + sum_i B_i S_i^z),
    returning (num_chains, L, 3) unit spins. For low T and large delta, use
    `thermo.sample_equilibrated_local_gibbs` to verify convergence against the transfer operator.
    """
    length = beta_profile.shape[0]
    if length % 2 != 0:
        raise ValueError(f"Lattice size L must be even, got L={length}.")
    if field_profile.shape != (length,):
        raise ValueError("beta_profile and field_profile must both have shape (L,).")

    device = beta_profile.device
    dtype = beta_profile.dtype

    if initial_spins is None:
        raw = torch.randn((num_chains, length, 3), device=device, dtype=dtype, generator=generator)
        spins = raw / torch.linalg.norm(raw, dim=-1, keepdim=True)
    else:
        if initial_spins.shape != (num_chains, length, 3):
            raise ValueError(f"initial_spins must have shape {(num_chains, length, 3)}.")
        spins = initial_spins.clone().to(device=device, dtype=dtype)

    beta = beta_profile.unsqueeze(0).expand(num_chains, length)
    b_field = field_profile.unsqueeze(0).expand(num_chains, length)

    beta_even = beta[:, 0::2].unsqueeze(-1)
    beta_odd = beta[:, 1::2].unsqueeze(-1)
    beta_odd_rolled = torch.roll(beta_odd, shifts=1, dims=1)
    b_even = b_field[:, 0::2]
    b_odd = b_field[:, 1::2]
    aniso = torch.tensor([1.0, 1.0, float(delta)], device=device, dtype=dtype)

    for _ in range(num_sweeps):
        s_odd = spins[:, 1::2, :]
        kappa_even = (beta_odd_rolled * torch.roll(s_odd, shifts=1, dims=1) + beta_even * s_odd) * aniso
        kappa_even[..., 2] += b_even
        spins[:, 0::2, :] = _sample_von_mises_fisher_s2(kappa_even, generator)

        s_even = spins[:, 0::2, :]
        kappa_odd = (beta_even * s_even + beta_odd * torch.roll(s_even, shifts=-1, dims=1)) * aniso
        kappa_odd[..., 2] += b_odd
        spins[:, 1::2, :] = _sample_von_mises_fisher_s2(kappa_odd, generator)

    return spins
