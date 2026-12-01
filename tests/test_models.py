import pytest
import torch

from src.losses import SobolevRolloutLoss, conservation_drift
from src.models import FluxFormFNO1D, UnconstrainedFNO1D, build_model


@pytest.mark.parametrize("history_steps", [1, 4])
@pytest.mark.parametrize("nx", [16, 64, 128])
def test_flux_fno_shapes_and_grid_invariance(history_steps: int, nx: int):
    """Verify single-step, flux, and multi-step rollout shapes across smoke (16), full (64), and super-res (128) grids."""
    torch.manual_seed(0)
    model = FluxFormFNO1D(history_steps=history_steps, modes=16, width=24, num_layers=3)

    history = torch.randn(4, history_steps, 2, nx)
    delta = torch.linspace(0.6, 2.4, 4)

    flux = model.predict_flux(history, delta)
    u_next = model(history, delta)
    traj = model.rollout(history, delta, steps=5)

    assert flux.shape == (4, 2, nx)
    assert u_next.shape == (4, 2, nx)
    assert traj.shape == (4, 5, 2, nx)


def test_flux_fno_exact_conservation_vs_unconstrained_drift():
    """
    FluxFormFNO1D must conserve spatial means of m^z and e to floating-point precision
    over arbitrary autoregressive rollouts even with random untrained weights,
    whereas UnconstrainedFNO1D generically drifts.
    """
    torch.manual_seed(42)
    cfg = dict(history_steps=4, modes=12, width=24, num_layers=3, dt_macro=0.5, dx_macro=2.0)
    flux_model = FluxFormFNO1D(**cfg).double()
    unc_model = UnconstrainedFNO1D(**cfg).double()
    # Amplify projection weights so untrained drift is O(1) rather than suppressed by 0.01 init
    unc_model.backbone.proj[-1].weight.data.mul_(20.0)
    flux_model.backbone.proj[-1].weight.data.mul_(20.0)

    history = torch.randn(6, 4, 2, 64, dtype=torch.float64)
    delta = torch.tensor([0.5, 1.0, 1.2, 1.6, 2.0, 2.5], dtype=torch.float64)

    flux_rollout = flux_model.rollout(history, delta, steps=40)
    unc_rollout = unc_model.rollout(history, delta, steps=40)

    flux_drift = conservation_drift(flux_rollout, history[:, -1]).item()
    unc_drift = conservation_drift(unc_rollout, history[:, -1]).item()

    assert flux_drift < 1e-13
    assert unc_drift > 1e-3


def test_homogeneous_equilibrium_is_exact_fixed_point_of_flux_fno():
    """
    By periodic translation equivariance, any spatially uniform state u(x) == u_0 must produce
    a spatially uniform bond current j_{i+1/2} == j_0, whose discrete divergence vanishes identically.
    """
    torch.manual_seed(7)
    model = FluxFormFNO1D(history_steps=2, modes=12, width=16, num_layers=2).double()

    u0 = torch.tensor([[[0.4], [-0.8]], [[-0.2], [-0.5]], [[0.0], [-1.1]]], dtype=torch.float64)
    history = u0.unsqueeze(1).expand(3, 2, 2, 32).clone()
    delta = torch.tensor([0.8, 1.0, 2.2], dtype=torch.float64)

    rollout = model.rollout(history, delta, steps=20)
    max_deviation = torch.max(torch.abs(rollout - history[:, -1:].expand_as(rollout))).item()
    assert max_deviation < 1e-14


def test_parameter_parity_and_sobolev_rollout_backward():
    """Ensure FluxForm and Unconstrained baselines have identical parameter counts and clean BPTT gradients."""
    torch.manual_seed(11)
    cfg = dict(history_steps=4, modes=12, width=32, num_layers=4)
    flux_model = build_model("flux", **cfg)
    unc_model = build_model("unconstrained", **cfg)

    n_flux = sum(p.numel() for p in flux_model.parameters())
    n_unc = sum(p.numel() for p in unc_model.parameters())
    assert n_flux == n_unc

    history = torch.randn(5, 4, 2, 32)
    targets = torch.randn(5, 6, 2, 32)
    delta = torch.linspace(0.5, 2.5, 5)

    criterion = SobolevRolloutLoss(dx=2.0, grad_weight=0.2)
    preds = flux_model.rollout(history, delta, steps=6)
    loss, metrics = criterion(preds, targets)
    loss.backward()

    assert torch.isfinite(loss).item()
    assert metrics["mse"] > 0.0 and metrics["grad_mse"] > 0.0
    for name, param in flux_model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient in {name}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero gradient in {name}"