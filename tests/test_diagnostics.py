import math
import torch
import torch.nn as nn

from scripts.evaluate import _ring_pulse_variance_growth
from src.diagnostics import (
    estimate_green_kubo,
    linearized_dispersion,
    onsager_consistency_metrics,
    scan_state_space_passivity,
)
from src.losses import (
    cross_replica_target_noise_floor,
    ensemble_noise_floor,
    leave_one_out_replica_targets,
)
from src.models import (
    FluxFormFNO1D,
    GreenKuboPDEBaseline,
    LinearFickBaseline,
    LocalConstitutiveNet,
    UnconstrainedFNO1D,
)
from src.simulator import compute_energy_density
from src.thermo import homogeneous_thermo, sample_equilibrated_local_gibbs, static_susceptibility


def test_static_susceptibility_symmetry_positivity_and_fluctuation_identity():
    """Verify Maxwell symmetry, positive-definiteness, and chi == L * Cov(u_tot) against MC."""
    beta, field, delta = 1.2, 0.4, 1.5
    chi = static_susceptibility(beta, field, delta)
    eigvals = torch.linalg.eigvalsh(chi)
    assert eigvals[0].item() > 0.0

    # Check raw mixed partials agree before symmetrization
    eps = 1e-5
    d_em = (homogeneous_thermo(beta, field + eps, delta)["e"] - homogeneous_thermo(beta, field - eps, delta)["e"]) / (2 * eps)
    d_me = -(homogeneous_thermo(beta + eps, field, delta)["mz"] - homogeneous_thermo(beta - eps, field, delta)["mz"]) / (2 * eps)
    assert abs((d_em - d_me).item()) < 1e-9

    # Fluctuation-susceptibility theorem on a ring of L = 32 sites
    length = 32
    gen = torch.Generator().manual_seed(7)
    spins, rep = sample_equilibrated_local_gibbs(
        8000, torch.full((length,), beta, dtype=torch.float64),
        torch.full((length,), field, dtype=torch.float64), delta, generator=gen,
    )
    assert rep.passed
    mz_tot = spins[..., 2].sum(dim=-1)
    e_tot = compute_energy_density(spins, delta).sum(dim=-1)
    u_tot = torch.stack([mz_tot, e_tot], dim=0)  # (2, B)
    cov_mc = torch.cov(u_tot) / length
    assert torch.max(torch.abs(cov_mc - chi)).item() < 0.03


def test_linearized_dispersion_recovers_local_diffusivity_and_z2():
    """For LocalConstitutiveNet, linearized D_eff must match D_theta(u0) and give z_eff = 2."""
    torch.manual_seed(3)
    u0 = torch.tensor([0.25, -0.6])
    delta = 1.4
    u_unif = u0.view(1, 1, 2, 1).expand(1, 1, 2, 64).double()

    model_s1 = LocalConstitutiveNet(history_steps=1, width=16, num_layers=2, dt_macro=0.1, dx_macro=2.0, substeps=1)
    with torch.no_grad():
        model_s1.mlp[-1].bias.copy_(torch.tensor([-2.2, -0.05, -0.06, 0.08]))
    d_exact_s1 = model_s1.double().predict_diffusivity(u_unif, delta)[0, :, :, 0]
    disp_s1 = linearized_dispersion(model_s1, u0, delta, nx=64)
    assert torch.max(torch.abs(disp_s1["D_eff"] - d_exact_s1)).item() < 1e-6
    assert abs(disp_s1["z_eff_lowk"].item() - 2.0) < 0.02

    model_s4 = LocalConstitutiveNet(history_steps=1, width=16, num_layers=2, dt_macro=0.1, dx_macro=2.0, substeps=4)
    with torch.no_grad():
        model_s4.mlp[-1].bias.copy_(torch.tensor([-5.4, -0.05, -0.06, 0.08]))
    d_exact_s4 = model_s4.double().predict_diffusivity(u_unif, delta)[0, :, :, 0]
    disp_s4 = linearized_dispersion(model_s4, u0, delta, nx=64)
    assert torch.max(torch.abs(disp_s4["D_eff"] - d_exact_s4)).item() < 2e-5
    assert abs(disp_s4["z_eff_lowk"].item() - 2.0) < 0.02


def test_companion_dispersion_handles_memory_window():
    torch.manual_seed(5)
    model = FluxFormFNO1D(history_steps=4, modes=8, width=16, num_layers=2, dt_macro=0.25, dx_macro=2.0)
    disp = linearized_dispersion(model, torch.tensor([0.1, -0.5]), delta=1.2, nx=32)
    assert disp["omega"].shape == (16, 2)
    assert torch.isfinite(disp["D_eff"]).all()


class _CattaneoMemoryModel(nn.Module):
    """
    Exact M=2 Cattaneo / Maxwell memory dynamics:
        j_n = alpha * j_{n-1} - (1 - alpha) * D * d_x u_n
        => u_{n+1} = u_n + alpha * (u_n - u_{n-1}) - (1 - alpha) * (dt / dx) * div(D d_x u_n).
    True hydrodynamic diffusivity is D, whereas a frozen-history perturbation returns (1 - alpha) D.
    """

    def __init__(self, d_mat: torch.Tensor, alpha: float = 0.6, dt_macro: float = 0.1, dx_macro: float = 2.0):
        super().__init__()
        self.history_steps = 2
        self.alpha = alpha
        self.dt_macro = dt_macro
        self.dx_macro = dx_macro
        self.d_param = nn.Parameter(d_mat.clone())

    def rollout(self, history: torch.Tensor, delta: torch.Tensor, steps: int = 1) -> torch.Tensor:
        buf = history
        preds = []
        for _ in range(steps):
            u_prev, u_curr = buf[:, 0], buf[:, 1]
            du_dx = (torch.roll(u_curr, shifts=-1, dims=-1) - u_curr) / self.dx_macro
            flux = -torch.einsum("ij,bjx->bix", self.d_param, du_dx)
            div_j = (flux - torch.roll(flux, shifts=1, dims=-1)) / self.dx_macro
            u_next = u_curr + self.alpha * (u_curr - u_prev) - (1.0 - self.alpha) * self.dt_macro * div_j
            preds.append(u_next)
            buf = torch.stack([u_curr, u_next], dim=1)
        return torch.stack(preds, dim=1)


def test_cattaneo_memory_eigenmodes_beat_frozen_history():
    d_true = torch.tensor([[0.40, 0.07], [0.05, 0.25]], dtype=torch.float64)
    model = _CattaneoMemoryModel(d_true, alpha=0.6, dt_macro=0.05, dx_macro=2.0)
    disp = linearized_dispersion(model, torch.tensor([0.2, -0.4]), delta=1.0, nx=128)
    # Companion hydrodynamic eigenmodes recover D (error O(dt * k_1^2) ~ 1e-4), NOT 0.4 * D
    assert torch.max(torch.abs(disp["D_eff"] - d_true)).item() < 5e-4


def test_fno_box_size_mismatch_causes_16x_spectral_inflation():
    """Document why `nx` passed to linearized_dispersion must match the training grid Nx."""
    model = UnconstrainedFNO1D(history_steps=1, modes=4, width=2, num_layers=1, dt_macro=0.25, dx_macro=2.0, project_mean=True).double()
    for p in model.parameters():
        p.data.zero_()
    # Construct pure linear spectral operator through lift -> spectral(m=1) -> proj? Note GELU(0)=0, GELU'(0)=0.5
    with torch.no_grad():
        model.backbone.lift.weight[:, :2, 0].copy_(torch.eye(2, dtype=torch.float64))
        model.backbone.blocks[0].pointwise.weight[:, :, 0].copy_(-2.0 * torch.eye(2, dtype=torch.float64))
        k1_16 = (2.0 / 2.0) * torch.sin(torch.tensor(torch.pi / 16.0, dtype=torch.float64))
        d_target = 0.30
        # Output du/dt = 0.5 * proj * spectral * lift(u) = -k1_16^2 * d_target * u at m=1
        model.backbone.blocks[0].spectral.weight_real[:, :, 1].copy_(-2.0 * (k1_16 ** 2) * d_target * torch.eye(2, dtype=torch.float64))
        model.backbone.proj[0].weight[:, :, 0].copy_(torch.eye(2, dtype=torch.float64))
        model.backbone.proj[2].weight[:, :, 0].copy_(2.0 * torch.eye(2, dtype=torch.float64))

    u0 = torch.zeros(2, dtype=torch.float64)
    d_at_16 = linearized_dispersion(model, u0, delta=1.5, nx=16)["D_eff"][0, 0].item()
    d_at_64 = linearized_dispersion(model, u0, delta=1.5, nx=64)["D_eff"][0, 0].item()
    assert abs(d_at_16 - d_target) < 1e-6
    assert 15.5 < (d_at_64 / d_at_16) < 16.2


def test_ring_pulse_variance_growth_matches_2Dt():
    nx, dx, dt, d_mm = 64, 2.0, 0.25, 0.35
    fick = LinearFickBaseline(dt_macro=dt, dx_macro=dx, substeps=20).double()
    fick.poly_weights[0].copy_(torch.tensor([[d_mm, 0.0], [0.0, 0.20]], dtype=torch.float64))

    theta = torch.linspace(0.0, 2.0 * torch.pi, nx + 1, dtype=torch.float64)[:-1] + torch.pi / nx
    u0 = torch.zeros((1, 1, 2, nx), dtype=torch.float64)
    u0[0, 0, 0] = 0.1 * torch.exp((torch.cos(theta - torch.pi) - 1.0) / (0.3 ** 2))
    fut = fick.rollout(u0, delta=1.5, steps=12)
    mz_traj = torch.cat([u0[0, :, 0], fut[0, :, 0]], dim=0)

    dsigma2 = _ring_pulse_variance_growth(mz_traj, dx_macro=dx)
    # Discrete Laplacian has k_eff^2 instead of k_phys^2 -> exact rate 2 * D * (k_eff / k_phys)^2
    k_phys = 2.0 * math.pi / (nx * dx)
    k_eff = (2.0 / dx) * math.sin(math.pi / nx)
    expected = 2.0 * d_mm * ((k_eff / k_phys) ** 2) * (torch.arange(13, dtype=torch.float64).numpy() * dt)
    assert abs(dsigma2[-1] - expected[-1]) < 5e-4


def test_green_kubo_and_onsager_reciprocity():
    """Equilibrium Green-Kubo at finite field B != 0 must satisfy L_me == L_em within MC error."""
    gk = estimate_green_kubo(
        beta=0.8, field=0.5, delta=1.6, length=32, num_chains=1024,
        num_replicas=4, dt=0.05, t_max=4.0, run_factor=3, seed=12,
    )
    metrics = onsager_consistency_metrics(gk["D"], gk["chi"], gk["D"])
    assert metrics["gk_rel_err"] < 1e-12
    assert metrics["min_sym_eig_L"] > 0.0
    # Off-diagonal asymmetry should be compatible with Monte Carlo SE
    asym = abs((gk["L"][0, 1] - gk["L"][1, 0]).item())
    se_scale = (gk["L_se"][0, 1] + gk["L_se"][1, 0]).item() + 1e-6
    assert asym < 4.0 * se_scale
    assert torch.isfinite(gk["D_two_thirds_tmax"]).all()
    assert gk["tail_rel_change"].item() >= 0.0


def test_state_space_passivity_scan():
    torch.manual_seed(9)
    model = LocalConstitutiveNet(history_steps=1, width=16, num_layers=2, dt_macro=0.25, dx_macro=2.0)
    scan = scan_state_space_passivity(
        model, nx=32, betas=(0.8, 1.4), fields=(0.0, 0.4), deltas=(0.8, 1.8)
    )
    assert scan["n_states"] == 8
    assert scan["min_re_omega"] > 0.0
    assert math.isfinite(scan["max_reciprocity_rel_err"])
    assert math.isfinite(scan["max_unmagnetized_cross_ratio"])


def test_cross_replica_scoring_prevents_correlated_noise_cheating():
    gen = torch.Generator().manual_seed(101)
    sigma = 0.05
    # Two independent noisy replicas with frozen correlated noise around true mean 0
    noise = sigma * torch.randn((128, 2, 1, 2, 16), generator=gen, dtype=torch.float64)
    replicas = noise.expand(128, 2, 10, 2, 16).clone()
    ens_mean = replicas.mean(dim=1)

    same_floor = ensemble_noise_floor(replicas[:, :, 1:]).mean().item()
    cross_floor = cross_replica_target_noise_floor(replicas[:, :, 1:]).mean().item()
    assert abs(cross_floor / same_floor - 2.0) < 1e-6

    # Same-ensemble persistence cheats with 0.0 < same_floor, while cross-replica persistence is ~2 * cross_floor
    same_persist_mse = ((ens_mean[:, :1] - ens_mean[:, 1:]) ** 2).mean().item()
    assert same_persist_mse < same_floor

    target_other = leave_one_out_replica_targets(replicas)[:, :, 1:]
    cross_persist_mse = ((replicas[:, :, :1] - target_other) ** 2).mean().item()
    oracle_mse = ((torch.zeros_like(target_other) - target_other) ** 2).mean().item()
    assert cross_persist_mse > 1.5 * cross_floor
    assert abs(oracle_mse - cross_floor) / cross_floor < 0.05


def test_companion_passivity_catches_unstable_memory_mode_and_offdiag_reciprocity():
    # alpha = -1.15 gives decaying slow mode (Re(omega_slow) > 0) but unstable memory mode |lambda| ~ 1.15 > 1
    d_true = torch.tensor([[0.35, 0.05], [0.05, 0.25]], dtype=torch.float64)
    model = _CattaneoMemoryModel(d_true, alpha=-1.15, dt_macro=0.1, dx_macro=2.0)
    disp = linearized_dispersion(model, torch.tensor([0.2, -0.4]), delta=1.0, nx=16)

    assert disp["omega"][:, 0].real.min().item() > 0.0
    assert disp["max_companion_modulus"].item() > 1.10
    assert disp["min_decay_rate_all_modes"].item() < 0.0

    scan = scan_state_space_passivity(model, nx=16, betas=(1.0,), fields=(0.0,), deltas=(1.0,))
    assert scan["n_mode_stable"] == 0
    assert scan["n_passive"] == 0

    # Off-diagonal reciprocity catches opposite-sign small couplings missed by Frobenius norm
    d_skew = torch.tensor([[2.0, -0.04], [0.04, 2.0]], dtype=torch.float64)
    ons = onsager_consistency_metrics(d_skew, torch.eye(2, dtype=torch.float64))
    assert ons["reciprocity_rel_err"] < 0.03
    assert ons["offdiag_reciprocity_err"] > 0.99


def test_green_kubo_cold_easy_axis_zero_field_and_clustered_inversion():
    gk = estimate_green_kubo(
        beta=2.35,
        field=0.0,
        delta=2.50,
        length=64,
        num_chains=256,
        num_replicas=4,
        dt=0.05,
        t_max=1.0,
        run_factor=2,
        seed=5,
    )
    assert torch.isfinite(gk["D"]).all()
    assert gk["D"][0, 0].item() > 0.0 and gk["D"][1, 1].item() > 0.0

    deltas = torch.tensor([2.2, 2.5], dtype=torch.float64)
    betas = torch.tensor([1.0, 2.35], dtype=torch.float64)
    fields = torch.tensor([0.0, 0.5], dtype=torch.float64)
    tb = torch.linspace(0.05, 2.8, 56, dtype=torch.float64)
    tf = 3.0 * (torch.linspace(0.0, 1.0, 64, dtype=torch.float64) ** 3)
    bb, ff = torch.meshgrid(tb, tf, indexing="ij")
    mz_m, e_m, dmz_db, dmz_df, de_db, de_df = [], [], [], [], [], []
    for d in deltas.tolist():
        th = homogeneous_thermo(bb, ff, d, n_quad=64)
        mz_m.append(th["mz"])
        e_m.append(th["e"])
        gb, gf = torch.gradient(th["mz"], spacing=(tb, tf))
        eb, ef = torch.gradient(th["e"], spacing=(tb, tf))
        dmz_db.append(gb)
        dmz_df.append(gf)
        de_db.append(eb)
        de_df.append(ef)

    table = {
        "deltas": deltas.float(),
        "betas": betas.float(),
        "fields": fields.float(),
        "d_table": torch.ones(2, 2, 2, 2, 2),
        "thermo_betas": tb.float(),
        "thermo_fields": tf.float(),
        "mz_mesh": torch.stack(mz_m, 0).float(),
        "e_mesh": torch.stack(e_m, 0).float(),
        "dmz_db": torch.stack(dmz_db, 0).float(),
        "dmz_df": torch.stack(dmz_df, 0).float(),
        "de_db": torch.stack(de_db, 0).float(),
        "de_df": torch.stack(de_df, 0).float(),
    }
    gk_pde = GreenKuboPDEBaseline(table).double()
    th_q = homogeneous_thermo(2.35, 0.0007, 2.50, n_quad=96)
    b_hat, f_hat = gk_pde._invert_blended_delta(
        torch.tensor([0]),
        torch.tensor([1]),
        torch.tensor([1.0], dtype=torch.float64),
        th_q["mz"].abs().view(1, 1),
        th_q["e"].view(1, 1),
    )
    assert abs(float(b_hat.item()) - 2.35) < 5e-3
    assert abs(float(f_hat.item()) - 0.0007) < 2e-4


def test_companion_dispersion_handles_high_k_complex_and_shift_modes():
    """Verify M>1 companion dispersion never selects shift-register null modes at high k."""
    bias = torch.tensor([0.0, 0.0, 5.0, -5.0])
    m1 = LocalConstitutiveNet(history_steps=1, width=16, num_layers=2, dt_macro=0.5, dx_macro=2.0, substeps=4)
    m4 = LocalConstitutiveNet(history_steps=4, width=16, num_layers=2, dt_macro=0.5, dx_macro=2.0, substeps=4)
    for model in (m1, m4):
        for p in model.parameters():
            p.data.zero_()
        model.mlp[-1].bias.data.copy_(bias)

    u0 = torch.tensor([0.0, -0.5])
    disp1 = linearized_dispersion(m1, u0, delta=1.2, nx=64)
    disp4 = linearized_dispersion(m4, u0, delta=1.2, nx=64)
    assert torch.allclose(disp4["D_eff"], disp1["D_eff"], atol=1e-6)
    assert torch.allclose(disp4["omega"].real, disp1["omega"].real, atol=1e-6)
    assert torch.allclose(disp4["omega"].imag.abs(), disp1["omega"].imag.abs(), atol=1e-6)
    assert torch.isfinite(disp4["omega"]).all()

    scan = scan_state_space_passivity(m4, nx=32, betas=(0.8,), fields=(0.0, 0.4), deltas=(1.2,))
    assert scan["n_states"] == 2
