import torch
from src.data import HydroTrajectoryDataset, coarse_grain_trajectory, sample_inhomogeneous_profiles


def test_coarse_graining_preserves_spatial_means():
    traj = torch.randn(15, 2, 32, dtype=torch.float64)
    coarse = coarse_grain_trajectory(traj, block_size=4)

    assert coarse.shape == (15, 2, 8)
    assert torch.max(torch.abs(coarse.mean(dim=-1) - traj.mean(dim=-1))).item() < 1e-14


def test_inhomogeneous_profiles_bounds_and_shapes():
    gen = torch.Generator().manual_seed(0)
    for kind in ("fourier", "domain_wall", "pulse"):
        beta, field = sample_inhomogeneous_profiles(length=64, kind=kind, generator=gen)
        assert beta.shape == (64,)
        assert field.shape == (64,)
        assert torch.all(beta >= 0.149)
        assert torch.isfinite(beta).all() and torch.isfinite(field).all()


def test_hydro_trajectory_dataset_window_slicing():
    trajs = torch.randn(5, 20, 2, 16)
    deltas = torch.linspace(0.5, 2.5, 5)
    ds = HydroTrajectoryDataset(trajs, deltas, history_steps=4, rollout_steps=6)

    # For T=20, M=4, K=6 -> 20 - 4 - 6 + 1 = 11 windows per trajectory -> 55 total
    assert len(ds) == 55
    history, targets, delta = ds[0]
    assert history.shape == (4, 2, 16)
    assert targets.shape == (6, 2, 16)
    assert delta.ndim == 0