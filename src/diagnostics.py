"""
Equilibrium Green-Kubo transport coefficients, Onsager consistency tests, and linearized
operator dispersion omega(k) around homogeneous equilibria.
"""

from __future__ import annotations
import copy
import itertools
import math
import torch
import torch.nn as nn

from src.simulator import compute_currents, yoshida4_step
from src.thermo import (
    finite_ring_susceptibility,
    homogeneous_thermo,
    sample_equilibrated_local_gibbs,
    static_susceptibility,
)


@torch.no_grad()
def estimate_green_kubo(
    beta: float,
    field: float,
    delta: float,
    length: int = 128,
    num_chains: int = 4096,
    num_replicas: int = 4,
    dt: float = 0.05,
    t_max: float = 15.0,
    run_factor: int = 3,
    device: torch.device | str = "cpu",
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    """
    Compute the 2x2 Onsager matrix L_{ab} = (1/L) int_0^{t_max} <J^a_tot(t) J^b_tot(0)>_eq dt
    and linear-response diffusivity D^{GK} = L chi^{-1} for u = [m^z, e], lambda = [+B, -beta].
    """
    if num_chains % num_replicas != 0:
        raise ValueError(f"num_chains={num_chains} must be divisible by num_replicas={num_replicas}.")
    dev = torch.device(device)
    gen = torch.Generator(device=dev).manual_seed(seed)

    beta_prof = torch.full((length,), float(beta), device=dev, dtype=torch.float32)
    field_prof = torch.full((length,), float(field), device=dev, dtype=torch.float32)
    spins, report = sample_equilibrated_local_gibbs(
        num_chains=num_chains,
        beta_profile=beta_prof,
        field_profile=field_prof,
        delta=delta,
        generator=gen,
    )
    if not report.passed:
        raise RuntimeError(f"Equilibrium sampling failed at (beta={beta}, B={field}, delta={delta}).")

    max_lag = max(1, int(round(t_max / dt)))
    total_steps = max_lag * max(2, run_factor)

    chains_per_rep = num_chains // num_replicas
    j_series = []
    for step in range(total_steps + 1):
        j_tot = compute_currents(spins, delta).sum(dim=-1)
        j_series.append(j_tot.reshape(num_replicas, chains_per_rep, 2).double().cpu())
        if step < total_steps:
            spins = yoshida4_step(spins, delta, dt)

    j_hist = torch.stack(j_series, dim=0)
    n_origins = total_steps + 1 - max_lag

    corrs = []
    for lag in range(max_lag + 1):
        j_t = j_hist[lag : lag + n_origins]
        j_0 = j_hist[:n_origins]
        c_rep = torch.einsum("trba,trbc->rac", j_t, j_0) / (n_origins * chains_per_rep * length)
        corrs.append(c_rep)
    c_stack = torch.stack(corrs, dim=0)

    weights = torch.ones(max_lag + 1, dtype=torch.float64)
    weights[0] = 0.5
    weights[-1] = 0.5
    l_reps = torch.einsum("t,trab->rab", weights * dt, c_stack)

    thermo = homogeneous_thermo(beta, field, delta)
    xi_max = max(float(thermo["xi_par"].item()), float(thermo["xi_perp"].item()))
    if xi_max > length / 8.0:
        chi = finite_ring_susceptibility(beta, field, delta, length=length)
    else:
        chi = static_susceptibility(beta, field, delta)
    chi_inv = torch.linalg.inv(chi)
    d_reps = l_reps @ chi_inv.unsqueeze(0)
    d_mean = d_reps.mean(dim=0)

    two_thirds_lag = max(1, (2 * max_lag) // 3)
    w_early = torch.ones(two_thirds_lag + 1, dtype=torch.float64)
    w_early[0] = 0.5
    w_early[-1] = 0.5
    l_early = torch.einsum("t,trab->rab", w_early * dt, c_stack[: two_thirds_lag + 1])
    d_early = (l_early @ chi_inv.unsqueeze(0)).mean(dim=0)
    tail_rel_change = torch.linalg.norm(d_mean - d_early) / (torch.linalg.norm(d_mean) + 1e-12)

    u0 = torch.stack([thermo["mz"], thermo["e"]])
    scale_se = 1.0 / math.sqrt(num_replicas) if num_replicas > 1 else 0.0

    return {
        "u0": u0,
        "chi": chi,
        "L": l_reps.mean(dim=0),
        "L_se": l_reps.std(dim=0, unbiased=num_replicas > 1) * scale_se if num_replicas > 1 else torch.zeros(2, 2, dtype=torch.float64),
        "D": d_mean,
        "D_se": d_reps.std(dim=0, unbiased=num_replicas > 1) * scale_se if num_replicas > 1 else torch.zeros(2, 2, dtype=torch.float64),
        "D_two_thirds_tmax": d_early,
        "tail_rel_change": tail_rel_change,
        "lags": torch.arange(max_lag + 1, dtype=torch.float64) * dt,
        "correlator": c_stack.mean(dim=1),
    }


@torch.no_grad()
def linearized_dispersion(
    model: nn.Module,
    u0: torch.Tensor,
    delta: float,
    nx: int,
    eps: float = 1e-5,
) -> dict[str, torch.Tensor]:
    """
    Linearize a trained model around the spatially uniform state u0 = [m^z_0, e_0] on `nx` cells
    (which must match the training box size Nx = L / dx for FNO spectral weights to map to the
    same physical wavenumbers k_m = 2*pi*m / (nx * dx)).

    For M > 1, constructs the 2M x 2M companion symbol C(k) across all M history slots and projects
    onto the 2D slow hydrodynamic invariant subspace (the two eigenmodes with eigenvalues closest
    to 1) via an orthonormal QR basis Q, yielding G_hydro(k) = Q_curr (Q^H C(k) Q) Q_curr^{-1}.
    This captures memory-kernel contributions that a frozen-history perturbation misses.
    """
    if nx < 4 or nx % 2 != 0:
        raise ValueError(f"nx must be an even integer >= 4, got nx={nx}.")
    m_dev = next(
        (t.device for t in itertools.chain(model.parameters(), model.buffers())),
        torch.device("cpu"),
    )
    model64 = copy.deepcopy(model).to(device=m_dev, dtype=torch.float64).eval()
    m_steps = int(getattr(model64, "history_steps", 1))
    dt = float(model64.dt_macro)
    dx = float(model64.dx_macro)

    base = u0.detach().to(device=m_dev, dtype=torch.float64).view(1, 1, 2, 1).expand(1, m_steps, 2, nx).clone()
    delta_t = torch.tensor([float(delta)], device=m_dev, dtype=torch.float64)

    m_idx = torch.arange(1, nx // 2 + 1, dtype=torch.float64)
    k_phys = (2.0 * math.pi * m_idx) / (nx * dx)
    k_eff = (2.0 / dx) * torch.sin(math.pi * m_idx / nx)

    pert = base.repeat(4 * m_steps, 1, 1, 1)
    for s in range(m_steps):
        pert[4 * s + 0, s, 0, 0] += eps
        pert[4 * s + 1, s, 0, 0] -= eps
        pert[4 * s + 2, s, 1, 0] += eps
        pert[4 * s + 3, s, 1, 0] -= eps
    out = model64.rollout(pert, delta_t.expand(4 * m_steps), steps=1)[:, 0]

    blocks = []
    for s in range(m_steps):
        ks = torch.stack([
            (out[4 * s + 0] - out[4 * s + 1]) / (2.0 * eps),
            (out[4 * s + 2] - out[4 * s + 3]) / (2.0 * eps),
        ], dim=1)
        blocks.append(torch.fft.rfft(ks, dim=-1).cpu()[:, :, 1:])  # (2, 2, K_pos)

    if m_steps == 1:
        g_hydro = blocks[0].permute(2, 0, 1)  # (K_pos, 2, 2)
        eigvals = torch.linalg.eigvals(g_hydro)
        all_vals = eigvals
        g_hydro0 = g_hydro[0]
    else:
        n_k = k_phys.shape[0]
        comp = torch.zeros((n_k, 2 * m_steps, 2 * m_steps), dtype=torch.complex128)
        for s in range(m_steps):
            comp[:, -2:, 2 * s : 2 * (s + 1)] = blocks[s].permute(2, 0, 1)
        for s in range(m_steps - 1):
            comp[:, 2 * s : 2 * (s + 1), 2 * (s + 1) : 2 * (s + 2)] = torch.eye(2, dtype=torch.complex128)

        all_vals, all_vecs = torch.linalg.eig(comp)  # (K_pos, 2M), (K_pos, 2M, 2M)
        curr_norm = torch.linalg.norm(all_vecs[:, -2:, :], dim=1)
        dist_to_one = torch.abs(all_vals - 1.0) + torch.where(curr_norm < 1e-12, 1e6, 0.0)
        idx = torch.argsort(dist_to_one, dim=-1)[:, :2]
        eigvals = torch.gather(all_vals, dim=-1, index=idx)

        # Orthonormal basis Q of the k->0 2D hydrodynamic subspace avoids eigenvector degeneracy issues
        v_slow0 = all_vecs[0][:, idx[0]]                          # (2M, 2)
        q_basis0, _ = torch.linalg.qr(v_slow0)                    # (2M, 2)
        b_sub0 = q_basis0.mH @ comp[0] @ q_basis0                 # (2, 2)
        q_curr0 = q_basis0[-2:, :]                                # (2, 2)
        g_hydro0 = q_curr0 @ b_sub0 @ torch.linalg.pinv(q_curr0)  # (2, 2)

    eye2 = torch.eye(2, dtype=torch.float64)
    d_eff = (eye2 - g_hydro0.real) / (dt * (k_eff[0] ** 2))

    safe_eigvals = torch.where(
        torch.abs(eigvals) > 1e-30,
        eigvals,
        torch.full_like(eigvals, 1e-30),
    )
    omega = -torch.log(safe_eigvals) / dt
    order = torch.argsort(omega.real, dim=-1)
    omega = torch.gather(omega, dim=-1, index=order)

    all_mod = torch.abs(all_vals)
    max_mod = all_mod.max().real
    min_decay_all = (-torch.log(torch.clamp(all_mod, min=1e-30)) / dt).min().real

    n_fit = min(4, k_eff.shape[0])
    re_slow = omega[:n_fit, 0].real
    if torch.all(re_slow > 1e-10):
        lx = torch.log(k_eff[:n_fit])
        ly = torch.log(re_slow)
        z_eff = ((lx - lx.mean()) * (ly - ly.mean())).sum() / ((lx - lx.mean()) ** 2).sum()
    else:
        z_eff = torch.tensor(float("nan"), dtype=torch.float64)

    return {
        "k": k_phys,
        "k_eff": k_eff,
        "omega": omega,
        "D_eff": d_eff,
        "z_eff_lowk": z_eff,
        "all_eigvals": all_vals,
        "max_companion_modulus": max_mod,
        "min_decay_rate_all_modes": min_decay_all,
    }


def onsager_consistency_metrics(
    d_model: torch.Tensor,
    chi: torch.Tensor,
    d_gk: torch.Tensor | None = None,
) -> dict[str, float]:
    """
    Check whether a learned 2x2 diffusivity matrix D_model respects linear irreversible
    thermodynamics for implied Onsager matrix L = D_model @ chi:
      - reciprocity_rel_err:     |L_01 - L_10| / ||L||_F  (Frobenius-normalized)
      - offdiag_reciprocity_err: |L_01 - L_10| / (|L_01| + |L_10| + eps)  (off-diagonal normalized)
      - min_sym_eig_L:           lambda_min((L + L^T)/2)  (>= 0 required by positive entropy production)
      - gk_rel_err:              ||D_model - D_gk||_F / ||D_gk||_F  (if D_gk provided)
    """
    l_mat = d_model.double() @ chi.double()
    l_sym = 0.5 * (l_mat + l_mat.T)
    recip = torch.abs(l_mat[0, 1] - l_mat[1, 0]) / (torch.linalg.norm(l_mat) + 1e-12)
    offdiag_recip = torch.abs(l_mat[0, 1] - l_mat[1, 0]) / (
        torch.abs(l_mat[0, 1]) + torch.abs(l_mat[1, 0]) + 1e-12
    )
    min_eig = torch.linalg.eigvalsh(l_sym)[0]

    out = {
        "reciprocity_rel_err": float(recip.item()),
        "offdiag_reciprocity_err": float(offdiag_recip.item()),
        "min_sym_eig_L": float(min_eig.item()),
    }
    if d_gk is not None:
        gk = d_gk.double()
        rel = torch.linalg.norm(d_model.double() - gk) / (torch.linalg.norm(gk) + 1e-12)
        out["gk_rel_err"] = float(rel.item())
    return out


@torch.no_grad()
def scan_state_space_passivity(
    model: nn.Module,
    nx: int,
    betas: tuple[float, ...] = (0.7, 1.2, 1.8),
    fields: tuple[float, ...] = (0.0, 0.4, 1.0),
    deltas: tuple[float, ...] = (0.75, 1.2, 2.0),
) -> dict[str, float | int]:
    """
    Scan linearized dispersion (across all 2M companion modes) and Onsager entropy-production
    positivity across a grid of homogeneous equilibrium states (beta, B, delta).
    """
    min_re_omega = float("inf")
    max_comp_mod = 0.0
    min_eig_l = float("inf")
    max_recip_err = 0.0
    max_mag_offdiag_recip = 0.0
    max_unmag_cross = 0.0
    n_mode_stable = 0
    n_entropy_pos = 0
    n_passive = 0
    n_total = 0

    for delta in deltas:
        for beta in betas:
            for field in fields:
                thermo = homogeneous_thermo(beta, field, delta)
                u0 = torch.stack([thermo["mz"], thermo["e"]])
                chi = static_susceptibility(beta, field, delta)
                disp = linearized_dispersion(model, u0, delta, nx=nx)
                ons = onsager_consistency_metrics(disp["D_eff"], chi)

                re_min_state = float(disp["min_decay_rate_all_modes"].item())
                mod_max_state = float(disp["max_companion_modulus"].item())
                min_re_omega = min(min_re_omega, re_min_state)
                max_comp_mod = max(max_comp_mod, mod_max_state)
                min_eig_l = min(min_eig_l, ons["min_sym_eig_L"])
                max_recip_err = max(max_recip_err, ons["reciprocity_rel_err"])
                if abs(field) < 1e-12:
                    d_eff = disp["D_eff"]
                    diag_norm = float(torch.hypot(d_eff[0, 0], d_eff[1, 1]).item()) + 1e-12
                    cross_norm = float(torch.hypot(d_eff[0, 1], d_eff[1, 0]).item())
                    max_unmag_cross = max(max_unmag_cross, cross_norm / diag_norm)
                else:
                    max_mag_offdiag_recip = max(max_mag_offdiag_recip, ons["offdiag_reciprocity_err"])

                mode_ok = re_min_state > 0.0
                ent_ok = ons["min_sym_eig_L"] > 0.0
                if mode_ok:
                    n_mode_stable += 1
                if ent_ok:
                    n_entropy_pos += 1
                if mode_ok and ent_ok:
                    n_passive += 1
                n_total += 1

    return {
        "n_states": n_total,
        "n_mode_stable": n_mode_stable,
        "n_entropy_positive": n_entropy_pos,
        "n_passive": n_passive,
        "min_re_omega": float(min_re_omega),
        "max_companion_modulus": float(max_comp_mod),
        "min_sym_eig_L": float(min_eig_l),
        "max_reciprocity_rel_err": float(max_recip_err),
        "max_magnetized_offdiag_reciprocity_err": float(max_mag_offdiag_recip),
        "max_unmagnetized_cross_ratio": float(max_unmag_cross),
    }
