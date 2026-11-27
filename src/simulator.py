"""
Batched symplectic simulator and exact Heat-Bath (Gibbs) sampler
for the 1D Classical XXZ Spin Chain with periodic boundary conditions.

Hamiltonian:
    H = - sum_{i=0}^{L-1} (S_i^x S_{i+1}^x + S_i^y S_{i+1}^y + delta * S_i^z S_{i+1}^z)

Equations of motion:
    dS_i / dt = S_i x H_eff,i
"""

from __future__ import annotations
import math
import torch

# 4th-order Forest-Ruth / Yoshida symplectic composition weights
_CBRT2 = 2.0 ** (1.0 / 3.0)
_YOSHIDA_W1 = 1.0 / (2.0 - _CBRT2)
_YOSHIDA_W0 = -_CBRT2 / (2.0 - _CBRT2)


def _rodrigues_rotate(spins: torch.Tensor, field: torch.Tensor, dt: float) -> torch.Tensor:
    """
    Exact integration of dS/dt = S x H for constant field H over step dt.
    Preserves ||S||_2 and (S . H) to machine precision.

    Args:
        spins: Tensor of shape (..., 3)
        field: Tensor of shape (..., 3)
        dt: Scalar timestep
    """
    norm = torch.linalg.norm(field, dim=-1, keepdim=True)
    safe_norm = torch.clamp(norm, min=1e-15)
    axis = field / safe_norm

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
    """Compute H_eff,i = (S_{i-1}^x + S_{i+1}^x, S_{i-1}^y + S_{i+1}^y, delta*(S_{i-1}^z + S_{i+1}^z))."""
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
    """Rotate either even (parity=0) or odd (parity=1) sublattice spins in-place on a clone."""
    out = spins.clone()
    s_even = out[:, 0::2, :]
    s_odd = out[:, 1::2, :]

    if parity == 0:
        # Even site 2k has left neighbor (2k - 1 mod L) and right neighbor (2k + 1)
        left = torch.roll(s_odd, shifts=1, dims=1)
        right = s_odd
        h_eff = _effective_field_from_neighbors(left, right, delta)
        out[:, 0::2, :] = _rodrigues_rotate(s_even, h_eff, dt)
    else:
        # Odd site (2k + 1) has left neighbor 2k and right neighbor (2k + 2 mod L)
        left = s_even
        right = torch.roll(s_even, shifts=-1, dims=1)
        h_eff = _effective_field_from_neighbors(left, right, delta)
        out[:, 1::2, :] = _rodrigues_rotate(s_odd, h_eff, dt)

    return out


def strang_step(spins: torch.Tensor, delta: float | torch.Tensor, dt: float) -> torch.Tensor:
    """2nd-order symmetric Strang sublattice splitting step."""
    spins = _sublattice_step(spins, delta, 0.5 * dt, parity=0)
    spins = _sublattice_step(spins, delta, dt, parity=1)
    spins = _sublattice_step(spins, delta, 0.5 * dt, parity=0)
    return spins


def yoshida4_step(spins: torch.Tensor, delta: float | torch.Tensor, dt: float) -> torch.Tensor:
    """4th-order symmetric Yoshida symplectic step (exact Energy & ||S||=1, O(dt^4) M^z)."""
    spins = strang_step(spins, delta, _YOSHIDA_W1 * dt)
    spins = strang_step(spins, delta, _YOSHIDA_W0 * dt)
    spins = strang_step(spins, delta, _YOSHIDA_W1 * dt)
    return spins


def compute_energy_density(spins: torch.Tensor, delta: float | torch.Tensor) -> torch.Tensor:
    """
    Site-symmetric local energy density e_i = 0.5 * (h_{i-1} + h_i),
    where bond energy h_i = -(S_i^x S_{i+1}^x + S_i^y S_{i+1}^y + delta * S_i^z S_{i+1}^z).
    Satisfies sum_i e_i == H identically.

    Returns:
        Tensor of shape (B, L)
    """
    s_next = torch.roll(spins, shifts=-1, dims=1)
    bond_energy = -(
        spins[..., 0] * s_next[..., 0]
        + spins[..., 1] * s_next[..., 1]
        + delta * spins[..., 2] * s_next[..., 2]
    )
    return 0.5 * (bond_energy + torch.roll(bond_energy, shifts=1, dims=1))


def compute_spin_current(spins: torch.Tensor) -> torch.Tensor:
    """
    Microscopic z-spin current J^z_{i+1/2} = S_i^y S_{i+1}^x - S_i^x S_{i+1}^y on bond (i, i+1).
    Satisfies exact continuity: d(S_i^z)/dt = -(J^z_{i+1/2} - J^z_{i-1/2}).

    Returns:
        Tensor of shape (B, L) where index i corresponds to bond (i, i+1).
    """
    s_next = torch.roll(spins, shifts=-1, dims=1)
    return spins[..., 1] * s_next[..., 0] - spins[..., 0] * s_next[..., 1]


def evolve(
    initial_spins: torch.Tensor,
    delta: float,
    dt: float,
    steps_per_snapshot: int,
    num_snapshots: int,
    method: str = "yoshida4",
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Evolve a batch of spin chains and record ensemble-averaged hydrodynamic profiles
    (m^z(x, t), e(x, t)) at evenly spaced macroscopic intervals.

    Args:
        initial_spins: (B, L, 3) tensor of unit spins (L must be even)
        delta: XXZ anisotropy parameter
        dt: Microscopic integration step size
        steps_per_snapshot: Number of micro-steps per saved macroscopic frame
        num_snapshots: Number of future snapshots to record (output has num_snapshots + 1 frames)
        method: 'yoshida4' or 'strang2'

    Returns:
        hydro_traj: Tensor of shape (num_snapshots + 1, 2, L) containing [m^z, e]
        final_spins: Tensor of shape (B, L, 3) at final time
    """
    if initial_spins.ndim != 3 or initial_spins.shape[-1] != 3:
        raise ValueError(f"Expected shape (B, L, 3), got {tuple(initial_spins.shape)}.")
    _, length, _ = initial_spins.shape
    if length % 2 != 0:
        raise ValueError(f"Lattice size L must be even for sublattice splitting, got L={length}.")

    step_fn = yoshida4_step if method == "yoshida4" else strang_step
    spins = initial_spins.clone()

    frames = []

    def _record_macro_state(s: torch.Tensor) -> torch.Tensor:
        mz = s[..., 2].mean(dim=0)
        energy = compute_energy_density(s, delta).mean(dim=0)
        return torch.stack([mz, energy], dim=0)

    frames.append(_record_macro_state(spins))

    for _ in range(num_snapshots):
        for _ in range(steps_per_snapshot):
            spins = step_fn(spins, delta, dt)
        frames.append(_record_macro_state(spins))

    return torch.stack(frames, dim=0), spins


def _sample_von_mises_fisher_s2(kappa_vec: torch.Tensor) -> torch.Tensor:
    """
    Overflow-safe exact sampling of unit vectors S in S^2 from p(S) propto exp(kappa_vec . S).

    Args:
        kappa_vec: Tensor of shape (..., 3)
    Returns:
        Unit vectors of shape (..., 3)
    """
    kappa = torch.linalg.norm(kappa_vec, dim=-1, keepdim=True)
    safe_kappa = torch.clamp(kappa, min=1e-12)
    u_axis = kappa_vec / safe_kappa

    # Sample cos(theta) = z in [-1, 1] via overflow-free inverse CDF:
    # z = 1 + ln(1 + V * (exp(-2*kappa) - 1)) / kappa
    v = torch.rand_like(kappa)
    z_nonzero = 1.0 + torch.log1p(v * torch.expm1(-2.0 * safe_kappa)) / safe_kappa
    z_zero = 1.0 - 2.0 * v
    z = torch.where(kappa > 1e-4, z_nonzero, z_zero)
    z = torch.clamp(z, -1.0, 1.0)

    sin_theta = torch.sqrt(torch.clamp(1.0 - z * z, min=0.0))
    phi = (2.0 * math.pi) * torch.rand_like(kappa)

    # Construct tangent basis (e1, e2) orthogonal to u_axis
    ref_x = torch.zeros_like(u_axis)
    ref_x[..., 0] = 1.0
    ref_y = torch.zeros_like(u_axis)
    ref_y[..., 1] = 1.0
    ref = torch.where(torch.abs(u_axis[..., 0:1]) < 0.9, ref_x, ref_y)

    # Handle kappa == 0 fallback axis cleanly
    default_axis = ref_x
    u_axis = torch.where(kappa > 1e-12, u_axis, default_axis)

    e1 = torch.cross(u_axis, ref, dim=-1)
    e1 = e1 / torch.clamp(torch.linalg.norm(e1, dim=-1, keepdim=True), min=1e-15)
    e2 = torch.cross(u_axis, e1, dim=-1)

    return z * u_axis + sin_theta * (torch.cos(phi) * e1 + torch.sin(phi) * e2)


def sample_local_gibbs(
    num_chains: int,
    beta_profile: torch.Tensor,
    field_profile: torch.Tensor,
    delta: float,
    num_sweeps: int = 50,
) -> torch.Tensor:
    """
    Exact even-odd Heat-Bath (Gibbs) sampler for the inhomogeneous Local Gibbs State:
        P({S_i}) propto exp( -sum_i beta_i * h_i + sum_i B_i * S_i^z )
    where h_i is the XXZ interaction on bond (i, i+1).

    Args:
        num_chains: Number of independent chains B to sample in parallel
        beta_profile: 1D tensor of shape (L,) giving bond inverse temperatures beta_i >= 0
        field_profile: 1D tensor of shape (L,) giving local Zeeman fields B_i
        delta: XXZ anisotropy parameter
        num_sweeps: Number of full even+odd Gibbs sweeps

    Returns:
        Sampled unit spin configurations of shape (num_chains, L, 3)
    """
    length = beta_profile.shape[0]
    if length % 2 != 0:
        raise ValueError(f"Lattice size L must be even, got L={length}.")
    if field_profile.shape != (length,):
        raise ValueError("beta_profile and field_profile must both have shape (L,).")

    device = beta_profile.device
    dtype = beta_profile.dtype

    # Initialize from uniform random spins on S^2
    raw = torch.randn((num_chains, length, 3), device=device, dtype=dtype)
    spins = raw / torch.linalg.norm(raw, dim=-1, keepdim=True)

    beta = beta_profile.unsqueeze(0).expand(num_chains, length)
    b_field = field_profile.unsqueeze(0).expand(num_chains, length)

    beta_even = beta[:, 0::2].unsqueeze(-1)
    beta_odd = beta[:, 1::2].unsqueeze(-1)
    beta_odd_rolled = torch.roll(beta_odd, shifts=1, dims=1)

    b_even = b_field[:, 0::2]
    b_odd = b_field[:, 1::2]

    aniso = torch.tensor([1.0, 1.0, float(delta)], device=device, dtype=dtype)

    for _ in range(num_sweeps):
        # 1. Resample even sites (2k) conditioned on frozen odd neighbors
        s_odd = spins[:, 1::2, :]
        left_odd = torch.roll(s_odd, shifts=1, dims=1)
        kappa_even = (beta_odd_rolled * left_odd + beta_even * s_odd) * aniso
        kappa_even[..., 2] = kappa_even[..., 2] + b_even
        spins[:, 0::2, :] = _sample_von_mises_fisher_s2(kappa_even)

        # 2. Resample odd sites (2k + 1) conditioned on frozen even neighbors
        s_even = spins[:, 0::2, :]
        right_even = torch.roll(s_even, shifts=-1, dims=1)
        kappa_odd = (beta_even * s_even + beta_odd * right_even) * aniso
        kappa_odd[..., 2] = kappa_odd[..., 2] + b_odd
        spins[:, 1::2, :] = _sample_von_mises_fisher_s2(kappa_odd)

    return spins