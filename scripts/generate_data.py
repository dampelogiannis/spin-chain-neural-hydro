"""
Generate coarse-grained hydrodynamic datasets (train / val / test / benchmarks)
from ensemble simulations of inhomogeneous Local Gibbs states in the 1D XXZ chain.

Usage:
    Quick laptop check (~3 seconds):
        python scripts/generate_data.py --smoke-test

    Full dataset (recommended on Colab T4 GPU, ~3 minutes):
        python scripts/generate_data.py
"""

from __future__ import annotations
import argparse
import math
from pathlib import Path
import sys
import time
import torch

# Ensure project root is on sys.path regardless of how the script is invoked
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import coarse_grain_trajectory, sample_inhomogeneous_profiles
from src.simulator import evolve, sample_local_gibbs


def generate_split(
    num_samples: int,
    length: int,
    block_size: int,
    num_chains: int,
    gibbs_sweeps: int,
    dt: float,
    steps_per_snapshot: int,
    num_snapshots: int,
    seed: int,
    device: torch.device,
    label: str,
) -> dict[str, torch.Tensor | float | int]:
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)

    kinds = ["fourier", "domain_wall", "pulse"]
    trajectories = []
    deltas = []

    t_start = time.time()
    for i in range(num_samples):
        kind = kinds[i % len(kinds)]
        delta = 0.5 + 2.0 * torch.rand((), generator=gen).item()  # Uniform in [0.5, 2.5]

        beta_prof, field_prof = sample_inhomogeneous_profiles(
            length=length, kind=kind, generator=gen, device=device, dtype=torch.float32
        )
        spins0 = sample_local_gibbs(
            num_chains=num_chains,
            beta_profile=beta_prof,
            field_profile=field_prof,
            delta=delta,
            num_sweeps=gibbs_sweeps,
        )
        hydro_micro, _ = evolve(
            initial_spins=spins0,
            delta=delta,
            dt=dt,
            steps_per_snapshot=steps_per_snapshot,
            num_snapshots=num_snapshots,
            method="yoshida4",
        )
        hydro_coarse = coarse_grain_trajectory(hydro_micro, block_size=block_size).cpu()

        trajectories.append(hydro_coarse)
        deltas.append(delta)

        if (i + 1) % max(1, num_samples // 5) == 0 or (i + 1) == num_samples:
            mz_drift = abs(hydro_coarse[-1, 0].mean().item() - hydro_coarse[0, 0].mean().item())
            e_drift = abs(hydro_coarse[-1, 1].mean().item() - hydro_coarse[0, 1].mean().item())
            elapsed = time.time() - t_start
            print(
                f"[{label} {i+1:3d}/{num_samples}] delta={delta:.2f} ({kind:11s}) | "
                f"|d<m^z>|={mz_drift:.2e}, |d<e>|={e_drift:.2e} | {elapsed:.1f}s"
            )

    return {
        "trajectories": torch.stack(trajectories, dim=0),
        "deltas": torch.tensor(deltas, dtype=torch.float32),
        "dt_macro": float(dt * steps_per_snapshot),
        "dx_macro": float(block_size),
        "lattice_size": int(length),
        "block_size": int(block_size),
        "num_chains": int(num_chains),
    }


def generate_canonical_benchmarks(
    length: int,
    block_size: int,
    num_chains: int,
    gibbs_sweeps: int,
    dt: float,
    steps_per_snapshot: int,
    num_snapshots: int,
    device: torch.device,
) -> dict[str, torch.Tensor | float | int]:
    """
    Generate 3 clean, interpretable physics test cases (with 2x ensemble averaging):
      1. Isotropic point (delta = 1.0) localized spin pulse at low temperature
      2. Easy-axis (delta = 2.0) localized spin pulse (normal Fickian diffusion)
      3. Strongly nonlinear spin + temperature domain wall at delta = 1.6
    """
    torch.manual_seed(9999)
    theta = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / length), length, device=device)
    bump = torch.exp((torch.cos(theta - math.pi) - 1.0) / (0.28 ** 2))
    wall = torch.tanh(torch.cos(theta - math.pi) / 0.22)

    specs = [
        ("isotropic_pulse", 1.0, torch.full_like(theta, 1.8), 2.0 * bump),
        ("easy_axis_pulse", 2.0, torch.full_like(theta, 1.2), 2.0 * bump),
        ("nonlinear_domain_wall", 1.6, 1.2 + 0.8 * wall, 1.8 * wall),
    ]

    trajs = {}
    deltas = {}
    for name, delta, beta_prof, field_prof in specs:
        spins0 = sample_local_gibbs(
            num_chains=2 * num_chains,
            beta_profile=beta_prof,
            field_profile=field_prof,
            delta=delta,
            num_sweeps=gibbs_sweeps,
        )
        hydro_micro, _ = evolve(
            initial_spins=spins0,
            delta=delta,
            dt=dt,
            steps_per_snapshot=steps_per_snapshot,
            num_snapshots=num_snapshots,
            method="yoshida4",
        )
        trajs[name] = coarse_grain_trajectory(hydro_micro, block_size=block_size).cpu()
        deltas[name] = float(delta)
        print(f"[Benchmark] Generated '{name}' (delta={delta})")

    return {
        "trajectories": trajs,
        "deltas": deltas,
        "dt_macro": float(dt * steps_per_snapshot),
        "dx_macro": float(block_size),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate XXZ hydrodynamic dataset.")
    parser.add_argument("--smoke-test", action="store_true", help="Fast CPU sanity run (~3s).")
    parser.add_argument("--out-dir", type=str, default="data", help="Output directory.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running data generation on device: {device}")

    if args.smoke_test:
        cfg = dict(
            n_train=6, n_val=3, n_test=3,
            length=32, block_size=2, num_chains=64, gibbs_sweeps=20,
            dt=0.05, steps_per_snapshot=5, num_snapshots=16,
        )
    else:
        cfg = dict(
            n_train=140, n_val=30, n_test=30,
            length=128, block_size=2, num_chains=1024, gibbs_sweeps=50,
            dt=0.05, steps_per_snapshot=10, num_snapshots=80,
        )

    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    common = {k: cfg[k] for k in ("length", "block_size", "num_chains", "gibbs_sweeps", "dt", "steps_per_snapshot", "num_snapshots")}

    train_data = generate_split(num_samples=cfg["n_train"], seed=101, device=device, label="Train", **common)
    val_data = generate_split(num_samples=cfg["n_val"], seed=202, device=device, label="Val  ", **common)
    test_data = generate_split(num_samples=cfg["n_test"], seed=303, device=device, label="Test ", **common)
    bench_data = generate_canonical_benchmarks(device=device, **common)

    torch.save(train_data, out_dir / "train.pt")
    torch.save(val_data, out_dir / "val.pt")
    torch.save(test_data, out_dir / "test.pt")
    torch.save(bench_data, out_dir / "benchmarks.pt")
    print(f"\nSaved all datasets successfully to: {out_dir}")


if __name__ == "__main__":
    main()