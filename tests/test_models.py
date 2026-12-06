import pytest
import torch

from src.losses import SobolevRolloutLoss, conservation_drift
from src.models import (
    FluxFormFNO1D,
    LinearFickBaseline,
    LocalConstitutiveNet,
    UnconstrainedFNO1D,
    build_model,
)


@pytest.mark.parametrize("history_steps", [1, 4])
@pytest.mark.parametrize("nx", [16, 64, 128])
def test_flux_fno_shapes_across_grid_sizes(history_steps: int, nx: int):
    torch.manual_seed(0)
    model = FluxFormFNO1D(history_steps=history_steps, modes=16, width=24, num_layers=3)

    history = torch.randn(4, history_steps, 2, nx)
    delta = torch.linspace(0.6, 2.4, 4)

    assert model.predict_flux(history, delta).shape == (4, 2, nx)
    assert model(history, delta).shape == (4, 2, nx)
    assert model.rollout(history, delta, steps=5).shape == (4, 5, 2, nx)


def test_flux_fno_exact_conservation_vs_unconstrained_drift():
    torch.manual_seed(42)
    cfg = dict(history_steps=4, modes=12, width=24, num_layers=3, dt_macro=0.5, dx_macro=2.0)
    flux_model = FluxFormFNO1D(**cfg).double()
    unc_model = UnconstrainedFNO1D(**cfg).double()
    # Amplify output layer so untrained drift is not hidden by the 0.01 init scale
    unc_model.backbone.proj[-1].weight.data.mul_(20.0)
    flux_model.backbone.proj[-1].weight.data.mul_(20.0)

    history = torch.randn(6, 4, 2, 64, dtype=torch.float64)
    delta = torch.tensor([0.5, 1.0, 1.2, 1.6, 2.0, 2.5], dtype=torch.float64)

    flux_drift = conservation_drift(flux_model.rollout(history, delta, steps=40), history[:, -1]).item()
    unc_drift = conservation_drift(unc_model.rollout(history, delta, steps=40), history[:, -1]).item()

    assert flux_drift < 1e-13
    assert unc_drift > 1e-3


def test_homogeneous_equilibrium_is_exact_fixed_point_of_flux_fno():
    torch.manual_seed(7)
    model = FluxFormFNO1D(history_steps=2, modes=12, width=16, num_layers=2).double()

    u0 = torch.tensor([[[0.4], [-0.8]], [[-0.2], [-0.5]], [[0.0], [-1.1]]], dtype=torch.float64)
    history = u0.unsqueeze(1).expand(3, 2, 2, 32).clone()
    delta = torch.tensor([0.8, 1.0, 2.2], dtype=torch.float64)

    rollout = model.rollout(history, delta, steps=20)
    assert torch.max(torch.abs(rollout - history[:, -1:].expand_as(rollout))).item() < 1e-14


def test_parameter_parity_and_sobolev_rollout_backward():
    torch.manual_seed(11)
    cfg = dict(history_steps=4, modes=12, width=32, num_layers=4)
    flux_model = build_model("flux", **cfg)
    unc_model = build_model("unconstrained", **cfg)

    assert sum(p.numel() for p in flux_model.parameters()) == sum(p.numel() for p in unc_model.parameters())

    history = torch.randn(5, 4, 2, 32)
    targets = torch.randn(5, 6, 2, 32)
    delta = torch.linspace(0.5, 2.5, 5)

    criterion = SobolevRolloutLoss(dx=2.0, grad_weight=0.2)
    loss, metrics = criterion(flux_model.rollout(history, delta, steps=6), targets)
    loss.backward()

    assert torch.isfinite(loss).item()
    assert metrics["mse"] > 0.0 and metrics["grad_mse"] > 0.0
    for name, param in flux_model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient in {name}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero gradient in {name}"


def test_projected_fno_and_local_constitutive_conservation_and_locality():
    torch.manual_seed(19)
    proj = build_model("projected", history_steps=2, modes=8, width=16, num_layers=2).double()
    local = build_model("local", history_steps=2, width=32, num_layers=2).double()
    local_s1 = build_model("local", history_steps=2, width=32, num_layers=2, substeps=1).double()
    proj.backbone.proj[-1].weight.data.mul_(20.0)

    history = torch.randn(4, 2, 2, 32, dtype=torch.float64)
    delta = torch.tensor([0.7, 1.0, 1.6, 2.1], dtype=torch.float64)

    assert conservation_drift(proj.rollout(history, delta, steps=20), history[:, -1]).item() < 1e-13
    assert conservation_drift(local.rollout(history, delta, steps=20), history[:, -1]).item() < 1e-13

    # Step-averaged flux over substeps must satisfy exact discrete continuity
    u_next, mean_flux = local(history, delta, return_flux=True)
    div_j = (mean_flux - torch.roll(mean_flux, shifts=1, dims=-1)) / local.dx_macro
    assert torch.max(torch.abs((u_next - history[:, -1]) + local.dt_macro * div_j)).item() < 1e-14

    # Perturbing cell 10 changes instantaneous flux only on faces 9 and 10, and 1-substep state on 9, 10, 11
    h_pert = history.clone()
    h_pert[:, -1, 0, 10] += 0.5
    flux_diff = (local.predict_flux(h_pert, delta) - local.predict_flux(history, delta)).abs().amax(dim=(0, 1))
    outside_faces = torch.ones(32, dtype=torch.bool)
    outside_faces[[9, 10]] = False
    assert flux_diff[outside_faces].max().item() < 1e-15

    diff_s1 = (local_s1(h_pert, delta) - local_s1(history, delta)).abs().amax(dim=(0, 1))
    outside = torch.ones(32, dtype=torch.bool)
    outside[[9, 10, 11]] = False
    assert diff_s1[outside].max().item() < 1e-15


def test_flux_supervision_pins_uniform_flux_offset():
    """Flux loss penalizes a uniform current offset that state-only continuity cannot see."""
    torch.manual_seed(23)
    model = FluxFormFNO1D(history_steps=1, modes=6, width=16, num_layers=2)
    history = torch.randn(3, 1, 2, 16)
    targets = torch.randn(3, 4, 2, 16)
    target_flux = torch.zeros(3, 4, 2, 16)
    delta = torch.tensor([0.8, 1.2, 1.9])

    preds, pred_flux = model.rollout(history, delta, steps=4, return_fluxes=True)
    criterion = SobolevRolloutLoss(
        dx=2.0, grad_weight=0.2, flux_weight=0.5,
        channel_scale=torch.tensor([0.5, 0.1]), flux_scale=torch.tensor([0.2, 0.2]),
    )
    loss, metrics = criterion(preds, targets, pred_flux, target_flux)
    loss.backward()
    assert metrics["flux_mse"] > 0.0
    # Bias of the final 1x1 conv shifts j uniformly -> zero state-loss grad, nonzero flux-loss grad
    assert model.backbone.proj[-1].bias.grad.abs().sum().item() > 0.0


def test_linear_fick_baseline_recovers_true_diffusivity():
    torch.manual_seed(31)
    fick_true = LinearFickBaseline(dt_macro=0.2, dx_macro=2.0, substeps=4).double()
    fick_true.poly_weights.copy_(torch.tensor([
        [[0.40, 0.08], [0.05, 0.30]],
        [[-0.10, 0.02], [0.01, -0.05]],
        [[0.04, -0.01], [-0.02, 0.03]],
    ], dtype=torch.float64))

    deltas = torch.linspace(0.6, 2.2, 12, dtype=torch.float64)
    u0 = 0.2 * torch.randn(12, 1, 2, 32, dtype=torch.float64)
    fut = fick_true.rollout(u0, deltas, steps=6)
    trajs = torch.cat([u0, fut], dim=1)

    u_mid = 0.5 * (trajs[:, :-1] + trajs[:, 1:])
    du_dx = (torch.roll(u_mid, shifts=-1, dims=-1) - u_mid) / 2.0
    fluxes = -torch.einsum("bij,btjx->btix", fick_true.diffusivity(deltas), du_dx)

    fick_fit = LinearFickBaseline(dt_macro=0.2, dx_macro=2.0, substeps=4).double().fit(trajs, deltas, fluxes)
    assert torch.max(torch.abs(fick_fit.poly_weights - fick_true.poly_weights)).item() < 1e-12


def test_local_constitutive_cfl_stability_and_unforced_asymmetry():
    torch.manual_seed(37)
    model = LocalConstitutiveNet(history_steps=1, width=32, num_layers=3, dt_macro=0.5, dx_macro=2.0).double()
    with torch.no_grad():
        model.mlp[-1].weight.data.mul_(200.0)

    history = torch.randn(4, 1, 2, 32, dtype=torch.float64)
    delta = torch.tensor([0.6, 1.0, 1.6, 2.2], dtype=torch.float64)

    d_mat = model.predict_diffusivity(history, delta)
    # Permute (B, 2, 2, Nx) -> (B, Nx, 2, 2) for 2x2 eigenvalues
    eigs = torch.linalg.eigvals(d_mat.permute(0, 3, 1, 2))
    dt_sub = model.dt_macro / model.substeps
    cfl_bound = 0.5 * (model.dx_macro ** 2) / dt_sub
    assert (eigs.real > 0.0).all()
    assert (eigs.abs() < cfl_bound).all()
    assert (d_mat[:, 0, 1] - d_mat[:, 1, 0]).abs().max().item() > 1e-3

    rollout = model.rollout(history, delta, steps=80)
    assert torch.isfinite(rollout).all()
    assert conservation_drift(rollout, history[:, -1]).item() < 1e-12


def test_local_constitutive_represents_negative_diagonal_easy_axis_diffusivity():
    """Verify LocalConstitutiveNet can exactly express D_mm < 0 (e.g. delta=1.8 Green-Kubo) stably."""
    import math

    d_target = torch.tensor([[-0.531, -1.505], [2.442, 4.771]], dtype=torch.float64)
    model = LocalConstitutiveNet(history_steps=1, width=16, num_layers=2, dt_macro=0.5, dx_macro=2.0, substeps=4).double()

    dt_sub = model.dt_macro / model.substeps
    cfl_limit = 0.45 * (model.dx_macro ** 2) / dt_sub
    m = 0.5 * (d_target[0, 0] + d_target[1, 1]).item()
    delta_d = 0.5 * (d_target[0, 0] - d_target[1, 1]).item()
    d01, d10 = d_target[0, 1].item(), d_target[1, 0].item()

    r_max = 0.99 * min(m, cfl_limit - m)
    s_star = math.sqrt(abs(delta_d * delta_d + d01 * d10))
    u = s_star / r_max
    kappa = math.atanh(u) / u  # exact inverse of tanh(kappa * u) / (kappa * u) == 1 -> scale * raw == target

    with torch.no_grad():
        model.mlp[-1].weight.zero_()
        raw_m = math.log(m / (cfl_limit - m))
        model.mlp[-1].bias.copy_(
            torch.tensor([raw_m, kappa * delta_d, kappa * d01, kappa * d10], dtype=torch.float64)
        )

    history = 0.3 * torch.randn(3, 1, 2, 32, dtype=torch.float64)
    delta = torch.tensor([1.8, 1.8, 1.8], dtype=torch.float64)
    d_pred = model.predict_diffusivity(history, delta)[0, :, :, 0]

    assert d_pred[0, 0].item() < -0.5
    assert torch.max(torch.abs(d_pred - d_target)).item() < 1e-6

    rollout = model.rollout(history, delta, steps=80)
    assert torch.isfinite(rollout).all()
    assert conservation_drift(rollout, history[:, -1]).item() < 1e-12
