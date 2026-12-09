"""
Exact equilibrium thermodynamics of the 1D classical XXZ chain via transfer operators on S^2.

Gibbs weight (matching `simulator.sample_local_gibbs`):
    P({S}) ~ exp(sum_i beta_i (S_i^x S_{i+1}^x + S_i^y S_{i+1}^y + delta S_i^z S_{i+1}^z)
                      + sum_i B_i S_i^z).

expanding in phi to diagonilise every bond kernel into sectors m as:
    K^(m)(z, z') = 2 pi I_m(beta s s') exp(beta delta z z' + (B z + B' z') / 2),  s = sqrt(1 - z^2)
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
import torch

from src.simulator import _sample_von_mises_fisher_s2, compute_energy_density, sample_local_gibbs

_DTYPE = torch.float64


def _gauss_legendre(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    x, w = np.polynomial.legendre.leggauss(n)
    return torch.tensor(x, dtype=_DTYPE), torch.tensor(w, dtype=_DTYPE)


def _bond_kernels(
    beta: torch.Tensor,
    b_left: torch.Tensor,
    b_right: torch.Tensor,
    delta: float,
    z: torch.Tensor,
    w: torch.Tensor,
    sector: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetrized bond kernels A = W^(1/2) K W^(1/2), dA/dbeta, and removed log-shifts."""
    s = torch.sqrt(1.0 - z * z)
    zz = z[:, None] * z[None, :]
    ss = s[:, None] * s[None, :]
    sqw = torch.sqrt(w)[:, None] * torch.sqrt(w)[None, :]

    beta_ = beta[:, None, None]
    x = beta_ * ss
    expo = (
        beta_ * delta * zz
        + 0.5 * (b_left[:, None, None] * z[None, :, None] + b_right[:, None, None] * z[None, None, :])
        + x  # absorbed from exponentially scaled Bessel functions
    )
    shift = expo.amax(dim=(-2, -1))
    base = torch.exp(expo - shift[:, None, None]) * (2.0 * math.pi) * sqw

    if sector == 0:
        bessel = torch.special.i0e(x)
        d_bessel = torch.special.i1e(x)
    elif sector == 1:
        bessel = torch.special.i1e(x)
        i1_over_x = torch.where(x > 1e-6, bessel / torch.clamp(x, min=1e-6), 0.5 * torch.exp(-x))
        d_bessel = torch.special.i0e(x) - i1_over_x
    else:
        raise ValueError(f"Only azimuthal sectors 0 and 1 are implemented, got {sector}.")

    kernel = base * bessel
    d_kernel = base * (delta * zz * bessel + ss * d_bessel)
    return kernel, d_kernel, shift


def homogeneous_thermo(
    beta: torch.Tensor | float,
    field: torch.Tensor | float,
    delta: float,
    n_quad: int = 96,
) -> dict[str, torch.Tensor]:
    """Exact infinite-chain e, mz, and correlation lengths (xi_par, xi_perp) for uniform (beta, B)."""
    beta_t, field_t = torch.broadcast_tensors(
        torch.as_tensor(beta, dtype=_DTYPE), torch.as_tensor(field, dtype=_DTYPE)
    )
    shape = beta_t.shape
    beta_f, field_f = beta_t.reshape(-1), field_t.reshape(-1)
    z, w = _gauss_legendre(n_quad)

    a0, da0, _ = _bond_kernels(beta_f, field_f, field_f, delta, z, w, sector=0)
    a1, _, _ = _bond_kernels(beta_f, field_f, field_f, delta, z, w, sector=1)

    evals0, evecs0 = torch.linalg.eigh(a0)
    lam0, lam1 = evals0[:, -1], evals0[:, -2]
    v = evecs0[:, :, -1]

    # Hellmann-Feynman: d log(lambda) = <v| dA |v> / lambda
    dlog_dbeta = torch.einsum("pi,pij,pj->p", v, da0, v) / lam0
    da_dfield = a0 * 0.5 * (z[:, None] + z[None, :])
    dlog_dfield = torch.einsum("pi,pij,pj->p", v, da_dfield, v) / lam0
    lam_perp = torch.linalg.eigvalsh(a1)[:, -1]

    out = {
        "e": -dlog_dbeta,
        "mz": dlog_dfield,
        "xi_par": 1.0 / torch.log(lam0 / lam1),
        "xi_perp": 1.0 / torch.log(lam0 / lam_perp),
    }
    return {k: val.reshape(shape) for k, val in out.items()}


def static_susceptibility(
    beta: float,
    field: float,
    delta: float,
    n_quad: int = 96,
    eps: float = 1e-5,
) -> torch.Tensor:
    """
    Exact 2x2 static susceptibility matrix chi_{ab} = d<u_a> / d(lambda_b) for u = (m^z, e) and
    conjugate parameters lambda = (+B, -beta). Symmetric positive-definite by convexity of log Z.
    """
    if beta < 2.0 * eps:
        raise ValueError(f"beta={beta} must exceed 2*eps={2.0 * eps} for central differencing.")
    b_plus = homogeneous_thermo(beta, field + eps, delta, n_quad=n_quad)
    b_minus = homogeneous_thermo(beta, field - eps, delta, n_quad=n_quad)
    t_plus = homogeneous_thermo(beta - eps, field, delta, n_quad=n_quad)   # d(-beta) = +eps
    t_minus = homogeneous_thermo(beta + eps, field, delta, n_quad=n_quad)  # d(-beta) = -eps

    chi_mm = (b_plus["mz"] - b_minus["mz"]) / (2.0 * eps)
    chi_em = (b_plus["e"] - b_minus["e"]) / (2.0 * eps)
    chi_me = (t_plus["mz"] - t_minus["mz"]) / (2.0 * eps)
    chi_ee = (t_plus["e"] - t_minus["e"]) / (2.0 * eps)
    chi = torch.stack([torch.stack([chi_mm, chi_me]), torch.stack([chi_em, chi_ee])])
    return 0.5 * (chi + chi.T)


def finite_ring_susceptibility(
    beta: float,
    field: float,
    delta: float,
    length: int,
    n_quad: int = 96,
    eps: float = 1e-4,
) -> torch.Tensor:
    """
    Exact finite-ring 2x2 static susceptibility chi_{ab} = d<u_a>/d(lambda_b) on a periodic
    chain of `length` sites, matching the finite-L Gibbs ensemble when xi_par is comparable to L.
    """
    if beta < 2.0 * eps:
        raise ValueError(f"beta={beta} must exceed 2*eps={2.0 * eps} for central differencing.")
    b_prof = torch.full((length,), float(beta), dtype=_DTYPE)
    f_prof = torch.full((length,), float(field), dtype=_DTYPE)

    b_plus = local_gibbs_expectations(b_prof, f_prof + eps, delta, n_quad=n_quad)
    b_minus = local_gibbs_expectations(b_prof, f_prof - eps, delta, n_quad=n_quad)
    t_plus = local_gibbs_expectations(b_prof - eps, f_prof, delta, n_quad=n_quad)
    t_minus = local_gibbs_expectations(b_prof + eps, f_prof, delta, n_quad=n_quad)

    chi_mm = (b_plus["mz"].mean() - b_minus["mz"].mean()) / (2.0 * eps)
    chi_em = (b_plus["e"].mean() - b_minus["e"].mean()) / (2.0 * eps)
    chi_me = (t_plus["mz"].mean() - t_minus["mz"].mean()) / (2.0 * eps)
    chi_ee = (t_plus["e"].mean() - t_minus["e"].mean()) / (2.0 * eps)
    chi = torch.stack([torch.stack([chi_mm, chi_me]), torch.stack([chi_em, chi_ee])])
    return 0.5 * (chi + chi.T)


def _ring_environments(kernels: torch.Tensor, shifts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-bond ring environments M_i = A_{i+1} ... A_{L-1} A_0 ... A_{i-1} and their log-scales."""
    length, n, _ = kernels.shape
    eye = torch.eye(n, dtype=_DTYPE)

    prefix = torch.empty_like(kernels)
    log_prefix = torch.zeros(length, dtype=_DTYPE)
    cur, log_cur = eye, torch.zeros((), dtype=_DTYPE)
    for i in range(length):
        prefix[i], log_prefix[i] = cur, log_cur
        cur = cur @ kernels[i]
        scale = cur.abs().max()
        cur = cur / scale
        log_cur = log_cur + torch.log(scale) + shifts[i]

    suffix = torch.empty_like(kernels)
    log_suffix = torch.zeros(length, dtype=_DTYPE)
    cur, log_cur = eye, torch.zeros((), dtype=_DTYPE)
    for i in range(length - 1, -1, -1):
        suffix[i], log_suffix[i] = cur, log_cur
        cur = kernels[i] @ cur
        scale = cur.abs().max()
        cur = cur / scale
        log_cur = log_cur + torch.log(scale) + shifts[i]

    env = suffix @ prefix
    env_scale = env.abs().amax(dim=(-2, -1))
    env = env / env_scale[:, None, None]
    return env, log_prefix + log_suffix + torch.log(env_scale)


def local_gibbs_expectations(
    beta_profile: torch.Tensor,
    field_profile: torch.Tensor,
    delta: float,
    n_quad: int = 96,
) -> dict[str, torch.Tensor]:
    """
    Exact finite-ring <S_i^z> and site energy <e_i> = (<h_{i-1}> + <h_i>) / 2 for an arbitrary
    inhomogeneous local Gibbs profile (summing azimuthal sectors m = 0 and m = +-1).
    """
    beta = beta_profile.detach().to("cpu", _DTYPE)
    field = field_profile.detach().to("cpu", _DTYPE)
    z, w = _gauss_legendre(n_quad)
    b_left, b_right = field, torch.roll(field, shifts=-1)

    log_z_sectors, dlog_dbeta, mz = [], [], []
    for sector, multiplicity in ((0, 1.0), (1, 2.0)):
        kernels, d_kernels, shifts = _bond_kernels(beta, b_left, b_right, delta, z, w, sector)
        env, log_env = _ring_environments(kernels, shifts)
        trace = torch.einsum("ijk,ikj->i", kernels, env)
        trace_d = torch.einsum("ijk,ikj->i", d_kernels, env)
        trace_z = torch.einsum("j,ijk,ikj->i", z, kernels, env)

        log_z = torch.log(torch.clamp(trace, min=1e-300)) + log_env + shifts + math.log(multiplicity)
        log_z_sectors.append(log_z)
        dlog_dbeta.append(trace_d / trace)
        mz.append(trace_z / trace)

    log_z_all = torch.stack(log_z_sectors)
    weights = torch.softmax(log_z_all, dim=0)
    bond_energy = -(weights * torch.stack(dlog_dbeta)).sum(0)
    mz_site = (weights * torch.stack(mz)).sum(0)
    e_site = 0.5 * (bond_energy + torch.roll(bond_energy, shifts=1))
    return {
        "mz": mz_site,
        "e": e_site,
        "bond_energy": bond_energy,
        "sector1_weight": weights[1].max(),
        "log_z_spread": (log_z_all[0].max() - log_z_all[0].min()),
    }


@dataclass
class EquilibrationReport:
    passed: bool
    sweeps: int
    chi2_per_dof: float
    max_abs_err_mz: float
    max_abs_err_e: float


def equilibration_statistics(
    spins: torch.Tensor,
    exact: dict[str, torch.Tensor],
    delta: float,
) -> tuple[float, float, float]:
    """Per-site chi^2/dof and max absolute errors of ensemble <S^z>, <e> vs. exact reference."""
    num_chains = spins.shape[0]
    obs = {
        "mz": spins[..., 2].double(),
        "e": compute_energy_density(spins, delta).double(),
    }
    chi2_terms, max_err = [], {}
    for key, samples in obs.items():
        mean = samples.mean(dim=0).cpu()
        se = samples.std(dim=0).cpu() / math.sqrt(num_chains)
        err = mean - exact[key]
        chi2_terms.append((err / torch.clamp(se, min=1e-12)) ** 2)
        max_err[key] = err.abs().max().item()
    return torch.cat(chi2_terms).mean().item(), max_err["mz"], max_err["e"]


def informed_initial_spins(
    num_chains: int,
    exact_mz: torch.Tensor,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Independent spins matched to exact <S_i^z> so chains start in the right magnetization basin."""
    m = torch.clamp(exact_mz.to(device=device, dtype=dtype), -0.995, 0.995)
    kappa = m * (3.0 - m * m) / (1.0 - m * m)  # Pade inverse Langevin: coth(k) - 1/k ~= m
    kappa_vec = torch.zeros((num_chains, m.shape[0], 3), device=device, dtype=dtype)
    kappa_vec[..., 2] = kappa
    return _sample_von_mises_fisher_s2(kappa_vec, generator)


def transfer_bridge_initial_spins(
    num_chains: int,
    beta_profile: torch.Tensor,
    field_profile: torch.Tensor,
    delta: float,
    n_quad: int = 96,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """
    Exact 1D transfer-matrix Markov bridge initializer for z_i = S_i^z across the periodic ring
    (azimuthal sector m=0, capturing full Ising/easy-axis domain structure in O(L) time before
    Heat-Bath relaxation of continuous z and azimuthal angles phi).
    """
    device = beta_profile.device
    dtype = beta_profile.dtype
    beta_cpu = beta_profile.detach().to("cpu", _DTYPE)
    field_cpu = field_profile.detach().to("cpu", _DTYPE)
    length = int(beta_cpu.shape[0])

    z, w = _gauss_legendre(n_quad)
    b_left, b_right = field_cpu, torch.roll(field_cpu, shifts=-1)
    kernels, _, _ = _bond_kernels(beta_cpu, b_left, b_right, delta, z, w, sector=0)

    suffix: list[torch.Tensor] = [torch.empty(0)] * (length + 1)
    suffix[length] = torch.eye(n_quad, dtype=_DTYPE)
    cur = suffix[length]
    for i in range(length - 1, -1, -1):
        cur = kernels[i] @ cur
        cur = cur / torch.clamp(cur.abs().max(), min=1e-300)
        suffix[i] = cur

    cpu_gen: torch.Generator | None = None
    if generator is not None:
        if generator.device.type == "cpu":
            cpu_gen = generator
        else:
            seed_val = int(torch.randint(0, 2**31 - 1, (1,), device=generator.device, generator=generator).item())
            cpu_gen = torch.Generator(device="cpu").manual_seed(seed_val)

    p0 = torch.diagonal(suffix[0]).clamp(min=0.0)
    if float(p0.sum().item()) <= 0.0:
        p0 = torch.ones(n_quad, dtype=_DTYPE)
    q0 = torch.multinomial(p0, num_chains, replacement=True, generator=cpu_gen)
    qs = [q0]
    qc = q0
    for i in range(length - 1):
        probs = (kernels[i][qc, :] * suffix[i + 1][:, q0].T).clamp(min=0.0)
        probs = torch.where(probs.sum(dim=-1, keepdim=True) > 0.0, probs, torch.ones_like(probs))
        qc = torch.multinomial(probs, 1, generator=cpu_gen).squeeze(-1)
        qs.append(qc)

    z_init = z[torch.stack(qs, dim=1)].to(device=device, dtype=dtype)
    s_perp = torch.sqrt(torch.clamp(1.0 - z_init * z_init, min=0.0))
    if generator is None:
        phi = (2.0 * math.pi) * torch.rand((num_chains, length), device=device, dtype=dtype)
    else:
        phi = (2.0 * math.pi) * torch.rand((num_chains, length), generator=generator, device=device, dtype=dtype)
    return torch.stack([s_perp * torch.cos(phi), s_perp * torch.sin(phi), z_init], dim=-1)


def sample_equilibrated_local_gibbs(
    num_chains: int,
    beta_profile: torch.Tensor,
    field_profile: torch.Tensor,
    delta: float,
    min_sweeps: int = 400,
    max_sweeps: int = 4000,
    check_every: int = 400,
    chi2_tol: float = 2.0,
    generator: torch.Generator | None = None,
    exact: dict[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, EquilibrationReport]:
    """Heat-bath sampling from transfer_bridge_initial_spins, sweeping until chi^2/dof < chi2_tol."""
    if exact is None:
        exact = local_gibbs_expectations(beta_profile, field_profile, delta)

    init = transfer_bridge_initial_spins(
        num_chains, beta_profile, field_profile, delta, generator=generator
    )
    spins = sample_local_gibbs(
        num_chains, beta_profile, field_profile, delta,
        num_sweeps=min_sweeps, initial_spins=init, generator=generator,
    )
    sweeps = min_sweeps
    while True:
        chi2, err_mz, err_e = equilibration_statistics(spins, exact, delta)
        passed = chi2 < chi2_tol
        if passed or sweeps >= max_sweeps:
            return spins, EquilibrationReport(passed, sweeps, chi2, err_mz, err_e)
        spins = sample_local_gibbs(
            num_chains, beta_profile, field_profile, delta,
            num_sweeps=check_every, initial_spins=spins, generator=generator,
        )
        sweeps += check_every
