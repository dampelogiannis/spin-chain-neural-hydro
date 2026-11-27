import pytest
import torch

from src.simulator import (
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

    j_z = compute_spin_current(spins)
    div_j = j_z - torch.roll(j_z, shifts=1, dims=1)

    assert torch.max(torch.abs(dsz_dt + div_j)).item() < 1e-9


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
    """
    Non-conserved local observables (like <(S_i^z)^2> and <S_i^z S_{i+1}^z>) must remain
    stationary in time when initialized from the homogeneous Gibbs equilibrium state.
    Cross-validates sampler signs/anisotropy against Hamiltonian equations of motion.
    """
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