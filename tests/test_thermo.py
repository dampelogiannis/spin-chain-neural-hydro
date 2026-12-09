import math
import pytest
import torch

from src.losses import ensemble_noise_floor
from src.simulator import evolve, sample_local_gibbs
from src.thermo import (
    equilibration_statistics,
    finite_ring_susceptibility,
    homogeneous_thermo,
    local_gibbs_expectations,
    sample_equilibrated_local_gibbs,
    static_susceptibility,
)


@pytest.mark.parametrize("beta", [0.3, 1.0, 2.7])
def test_isotropic_energy_matches_closed_form(beta: float):
    e = homogeneous_thermo(beta, 0.0, 1.0)["e"].item()
    assert abs(e + (1.0 / math.tanh(beta) - 1.0 / beta)) < 1e-10


def test_decoupled_spins_match_langevin_function():
    b_field = 1.3
    mz = homogeneous_thermo(0.0, b_field, 1.7)["mz"].item()
    assert abs(mz - (1.0 / math.tanh(b_field) - 1.0 / b_field)) < 1e-10


def test_quadrature_converged_in_hardest_corner():
    for field in (0.0, 0.3):
        e48 = homogeneous_thermo(2.7, field, 2.5, n_quad=48)["e"].item()
        e192 = homogeneous_thermo(2.7, field, 2.5, n_quad=192)["e"].item()
        assert abs(e48 - e192) < 1e-9


@pytest.mark.parametrize("beta, delta, field", [(2.7, 2.5, 0.3), (1.2, 0.5, 0.0), (1.8, 1.6, -0.4)])
def test_uniform_ring_matches_infinite_chain(beta: float, delta: float, field: float):
    length = 128
    ring = local_gibbs_expectations(torch.full((length,), beta), torch.full((length,), field), delta)
    inf = homogeneous_thermo(beta, field, delta)
    assert torch.max(torch.abs(ring["e"] - inf["e"])).item() < 1e-6
    assert torch.max(torch.abs(ring["mz"] - inf["mz"])).item() < 1e-6
    assert ring["log_z_spread"].item() < 1e-9
    assert ring["sector1_weight"].item() < 1e-12


def test_inhomogeneous_reference_respects_ring_reflection():
    gen = torch.Generator().manual_seed(3)
    length = 32
    beta = 0.5 + torch.rand(length, generator=gen, dtype=torch.float64)
    field = torch.randn(length, generator=gen, dtype=torch.float64)
    ref = local_gibbs_expectations(beta, field, 1.4)
    rev = local_gibbs_expectations(torch.roll(beta.flip(0), -1), field.flip(0), 1.4)
    assert torch.max(torch.abs(rev["mz"] - ref["mz"].flip(0))).item() < 1e-10
    assert torch.max(torch.abs(rev["bond_energy"] - torch.roll(ref["bond_energy"].flip(0), -1))).item() < 1e-10


def _inhomogeneous_profile(length: int, beta0: float, beta_amp: float, b0: float, b_amp: float):
    theta = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / length), length, dtype=torch.float64)
    return beta0 + beta_amp * torch.cos(theta), b0 + b_amp * torch.sin(theta)


@pytest.mark.parametrize(
    "delta, beta0, beta_amp, b0, b_amp",
    [
        (1.0, 1.5, 0.8, 0.0, 1.5),
        (0.6, 1.8, 0.7, 0.3, 1.0),
        (2.5, 2.0, 0.6, 0.6, 0.4),
    ],
)
def test_sampler_matches_exact_inhomogeneous_reference(delta, beta0, beta_amp, b0, b_amp):
    torch.manual_seed(0)
    beta, field = _inhomogeneous_profile(32, beta0, beta_amp, b0, b_amp)
    exact = local_gibbs_expectations(beta, field, delta)
    spins = sample_local_gibbs(4000, beta, field, delta)
    chi2, err_mz, err_e = equilibration_statistics(spins, exact, delta)
    assert chi2 < 2.0, f"chi2/dof={chi2:.2f}, max err mz={err_mz:.4f}, e={err_e:.4f}"


def test_equilibration_check_detects_too_few_sweeps():
    torch.manual_seed(1)
    length, delta = 32, 2.5
    beta, field = torch.full((length,), 2.7, dtype=torch.float64), torch.full((length,), 0.3, dtype=torch.float64)
    exact = local_gibbs_expectations(beta, field, delta)

    short = sample_local_gibbs(2000, beta, field, delta, num_sweeps=50)
    chi2_short, _, _ = equilibration_statistics(short, exact, delta)
    assert chi2_short > 10.0

    _, report = sample_equilibrated_local_gibbs(
        2000, beta, field, delta, min_sweeps=200, max_sweeps=2000, check_every=200, exact=exact
    )
    assert report.passed and report.chi2_per_dof < 2.0


def test_sampler_continuation_and_generator_reproducibility():
    beta, field = _inhomogeneous_profile(16, 1.0, 0.3, 0.0, 0.5)
    a = sample_local_gibbs(8, beta, field, 1.2, num_sweeps=5, generator=torch.Generator().manual_seed(4))
    b = sample_local_gibbs(8, beta, field, 1.2, num_sweeps=5, generator=torch.Generator().manual_seed(4))
    assert torch.equal(a, b)
    c = sample_local_gibbs(8, beta, field, 1.2, num_sweeps=3, initial_spins=a)
    assert c.shape == a.shape
    assert torch.max(torch.abs(torch.linalg.norm(c, dim=-1) - 1.0)).item() < 1e-12


def test_replica_split_and_noise_floor_estimate():
    torch.manual_seed(5)
    length, num_chains = 16, 4096
    spins = sample_local_gibbs(num_chains, torch.full((length,), 0.5), torch.zeros(length), 1.0, num_sweeps=20)
    full, _ = evolve(spins, 1.0, dt=0.05, steps_per_snapshot=2, num_snapshots=3)
    reps, _ = evolve(spins, 1.0, dt=0.05, steps_per_snapshot=2, num_snapshots=3, num_replicas=4)
    assert reps.shape == (4, 4, 2, length)
    assert torch.max(torch.abs(reps.mean(dim=1) - full)).item() < 1e-6

    floor = ensemble_noise_floor(reps.permute(1, 0, 2, 3).unsqueeze(0))
    expected_mz = spins[..., 2].var(dim=0).mean().item() / num_chains
    assert 0.5 < floor[0].item() / expected_mz < 2.0


def test_cold_easy_axis_zero_field_equilibrates_via_transfer_bridge():
    gen = torch.Generator().manual_seed(7)
    _, report = sample_equilibrated_local_gibbs(
        512,
        torch.full((128,), 2.35),
        torch.zeros(128),
        delta=2.50,
        min_sweeps=200,
        max_sweeps=400,
        check_every=200,
        generator=gen,
    )
    assert report.passed
    assert report.sweeps == 200
    assert report.chi2_per_dof < 2.0

    chi_match = finite_ring_susceptibility(1.2, 0.4, 1.5, length=64)
    chi_inf = static_susceptibility(1.2, 0.4, 1.5)
    assert torch.max(torch.abs(chi_match - chi_inf)).item() < 1e-4

    chi_ring_cold = finite_ring_susceptibility(2.35, 0.0, 2.50, length=64)
    chi_inf_cold = static_susceptibility(2.35, 0.0, 2.50)
    assert 0.0 < chi_ring_cold[0, 0].item() < 64.0 < chi_inf_cold[0, 0].item()
