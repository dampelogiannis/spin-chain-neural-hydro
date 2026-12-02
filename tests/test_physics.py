import pytest
import torch

from src.data import coarse_grain_flux, coarse_grain_trajectory
from src.simulator import (
    compute_energy_current,
    compute_energy_density,
    compute_spin_current,
    evolve,
    sample_local_gibbs,
    yoshida4_step,
)


def _random_unit_spins(batch: int, length: int, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    raw = torch.randn((batch, length, 3), generator=gen, dtype=torch.float64)
    return raw / torch.linalg.norm(raw, dim=-1, keepdim=True)


def test_odd_lattice_size_raises():
    spins = _random_unit_spins(batch=2, length=15)
    with pytest.raises(ValueError, match="even"):
        evolve(spins, delta=1.2, dt=0.02, steps_per_snapshot=5, num_snapshots=2)


def test_unit_norm_and_exact_energy_conservation():
    spins0 = _random_unit_spins(batch=8, length=32, seed=42)
    delta = 1.45
    e0 = compute_energy_density(spins0, delta).sum(dim=-1)

    _, spins_final = evolve(
        spins0, delta=delta, dt=0.025, steps_per_snapshot=20, num_snapshots=10, method="yoshida4"
    )

    norms = torch.linalg.norm(spins_final, dim=-1)
    e_final = compute_energy_density(spins_final, delta).sum(dim=-1)

    assert torch.max(torch.abs(norms - 1.0)).item() < 1e-13
    assert torch.max(torch.abs(e_final - e0)).item() < 1e-12


def test_magnetization_fourth_order_scaling_and_so3_limit():
    spins0 = _random_unit_spins(batch=4, length=24, seed=7)
    delta = 1.7
    mz0 = spins0[..., 2].sum(dim=-1)

    # Total integration time T = 1.0 with dt = 0.05 (20 steps) vs dt = 0.025 (40 steps)
    _, s_coarse = evolve(spins0, delta=delta, dt=0.05, steps_per_snapshot=20, num_snapshots=1)
    _, s_fine = evolve(spins0, delta=delta, dt=0.025, steps_per_snapshot=40, num_snapshots=1)

    err_coarse = torch.max(torch.abs(s_coarse[..., 2].sum(dim=-1) - mz0)).item()
    err_fine = torch.max(torch.abs(s_fine[..., 2].sum(dim=-1) - mz0)).item()

    assert err_fine < 1e-6
    # 4th-order integrator should shrink error by ~2^4 = 16x when halving dt
    assert err_coarse / err_fine > 12.0

    # At isotropic point delta = 1.0, all 3 components of total spin are conserved
    m_vec0 = spins0.sum(dim=1)
    _, s_iso = evolve(spins0, delta=1.0, dt=0.01, steps_per_snapshot=100, num_snapshots=1)
    m_vec_final = s_iso.sum(dim=1)
    assert torch.max(torch.abs(m_vec_final - m_vec0)).item() < 1e-7


def test_microscopic_continuity_equation():
    spins = _random_unit_spins(batch=4, length=16, seed=99)
    delta = 1.3
    dt = 1e-5

    s_plus = yoshida4_step(spins, delta, +dt)
    s_minus = yoshida4_step(spins, delta, -dt)
    dsz_dt = (s_plus[..., 2] - s_minus[..., 2]) / (2.0 * dt)
    de_dt = (compute_energy_density(s_plus, delta) - compute_energy_density(s_minus, delta)) / (2.0 * dt)

    j_z = compute_spin_current(spins)
    j_e = compute_energy_current(spins, delta)
    div_jz = j_z - torch.roll(j_z, shifts=1, dims=1)
    div_je = j_e - torch.roll(j_e, shifts=1, dims=1)

    assert torch.max(torch.abs(dsz_dt + div_jz)).item() < 1e-9
    assert torch.max(torch.abs(de_dt + div_je)).item() < 1e-9


def test_coarse_grained_integrated_flux_continuity():
    spins = _random_unit_spins(batch=6, length=16, seed=21)
    delta, dt, steps, snaps, block = 1.6, 0.01, 20, 3, 2
    hydro, fluxes, _ = evolve(spins, delta=delta, dt=dt, steps_per_snapshot=steps, num_snapshots=snaps, return_fluxes=True)

    u_coarse = coarse_grain_trajectory(hydro, block_size=block)
    j_coarse = coarse_grain_flux(fluxes, block_size=block)
    dt_macro, dx_macro = dt * steps, float(block)

    du = u_coarse[1:] - u_coarse[:-1]
    div_j = (j_coarse - torch.roll(j_coarse, shifts=1, dims=-1)) / dx_macro
    assert torch.max(torch.abs(du + dt_macro * div_j)).item() < 2e-5


def test_gibbs_sampler_langevin_limit():
    torch.manual_seed(123)
    length = 8
    beta = torch.zeros(length, dtype=torch.float64)  # Decoupled spins (beta = 0)
    b_field = torch.linspace(-2.5, 2.5, length, dtype=torch.float64)
    b_field[length // 2] = 0.8  # Avoid exact zero for clean coth(B) - 1/B evaluation

    spins = sample_local_gibbs(
        num_chains=25_000, beta_profile=beta, field_profile=b_field, delta=1.5, num_sweeps=1
    )
    empirical_mz = spins[..., 2].mean(dim=0)
    exact_langevin = 1.0 / torch.tanh(b_field) - 1.0 / b_field

    assert torch.max(torch.abs(empirical_mz - exact_langevin)).item() < 0.015


def test_gibbs_measure_stationarity_under_hamiltonian_flow():
    """Non-conserved observables (<(S_i^z)^2>, <S_i^z S_{i+1}^z>) stay stationary under Hamiltonian flow."""
    torch.manual_seed(2026)
    length = 16
    delta = 2.0
    beta = torch.full((length,), 1.4, dtype=torch.float64)
    b_field = torch.full((length,), 0.4, dtype=torch.float64)

    spins0 = sample_local_gibbs(
        num_chains=3_000, beta_profile=beta, field_profile=b_field, delta=delta, num_sweeps=60
    )
    _, spins_t = evolve(spins0, delta=delta, dt=0.02, steps_per_snapshot=100, num_snapshots=1)

    sz2_0 = (spins0[..., 2] ** 2).mean().item()
    sz2_t = (spins_t[..., 2] ** 2).mean().item()

    zz_0 = (spins0[..., 2] * torch.roll(spins0[..., 2], -1, dims=1)).mean().item()
    zz_t = (spins_t[..., 2] * torch.roll(spins_t[..., 2], -1, dims=1)).mean().item()

    assert abs(sz2_t - sz2_0) < 0.015
    assert abs(zz_t - zz_0) < 0.015