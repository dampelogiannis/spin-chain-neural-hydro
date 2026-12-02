"""
Generate train / val / test / OOD / benchmark datasets from XXZ ensemble simulations.

in-distribution splits cover delta in [0.6, 2.2]; `ood_test.pt` covers the held-out extrapolation
bands [0.5, 0.6) U (2.2, 2.5]. Every trajectory stores coarse-grained conserved densities [m^z, e],
time-integrated inter-cell currents [j^z, j^E], and R=2 independent replicas.

Usage:
    python scripts/generate_data.py --smoke-test
    python scripts/generate_data.py
"""

from __future__ import annotations
import argparse
import math
from pathlib import Path
import sys
import time
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import coarse_grain_flux, coarse_grain_trajectory, sample_inhomogeneous_profiles
from src.simulator import evolve
from src.thermo import local_gibbs_expectations, sample_equilibrated_local_gibbs

ID_DELTA_RANGE = (0.6, 2.2)
OOD_LOW_RANGE = (0.5, 0.6)
OOD_HIGH_RANGE = (2.2, 2.5)


def _simulate_profile(
    beta_prof: torch.Tensor,
    field_prof: torch.Tensor,
    delta: float,
    cfg: dict,
    device: torch.device,
    generator: torch.Generator,
) -> tuple[torch.Tensor | None, torch.Tensor | None, object]:
    exact = local_gibbs_expectations(beta_prof, field_prof, delta)
    spins0, report = sample_equilibrated_local_gibbs(
        num_chains=cfg["num_chains"],
        beta_profile=beta_prof.to(device),
        field_profile=field_prof.to(device),
        delta=delta,
        min_sweeps=cfg["min_sweeps"],
        max_sweeps=cfg["max_sweeps"],
        check_every=cfg["check_every"],
        chi2_tol=cfg["chi2_tol"],
        generator=generator,
        exact=exact,
    )
    if not report.passed:
        return None, None, report

    hydro, fluxes, _ = evolve(
        initial_spins=spins0,
        delta=delta,
        dt=cfg["dt"],
        steps_per_snapshot=cfg["steps_per_snapshot"],
        num_snapshots=cfg["num_snapshots"],
        method="yoshida4",
        num_replicas=cfg["num_replicas"],
        return_fluxes=True,
    )
    t_steps, n_rep, _, length = hydro.shape
    bsize = cfg["block_size"]

    coarse_u = coarse_grain_trajectory(hydro.reshape(t_steps * n_rep, 2, length), bsize)
    coarse_u = coarse_u.reshape(t_steps, n_rep, 2, -1).permute(1, 0, 2, 3).contiguous().cpu()

    coarse_j = coarse_grain_flux(fluxes.reshape((t_steps - 1) * n_rep, 2, length), bsize)
    coarse_j = coarse_j.reshape(t_steps - 1, n_rep, 2, -1).permute(1, 0, 2, 3).contiguous().cpu()
    return coarse_u, coarse_j, report


def _metadata(cfg: dict) -> dict:
    return {
        "dt_macro": float(cfg["dt"] * cfg["steps_per_snapshot"]),
        "dx_macro": float(cfg["block_size"]),
        "lattice_size": int(cfg["length"]),
        "block_size": int(cfg["block_size"]),
        "num_chains": int(cfg["num_chains"]),
        "num_replicas": int(cfg["num_replicas"]),
        "id_delta_range": list(ID_DELTA_RANGE),
    }


def _sample_delta(idx: int, gen: torch.Generator, ood: bool) -> float:
    u = torch.rand((), generator=gen).item()
    if not ood:
        low, high = ID_DELTA_RANGE
    else:
        low, high = OOD_LOW_RANGE if idx % 2 == 0 else OOD_HIGH_RANGE
    return low + (high - low) * u


def generate_split(
    num_samples: int,
    cfg: dict,
    seed: int,
    device: torch.device,
    label: str,
    ood: bool = False,
) -> dict:
    gen = torch.Generator().manual_seed(seed)
    sim_gen = torch.Generator(device=device).manual_seed(seed + 1)

    kinds = ["fourier", "domain_wall", "pulse"]
    rep_u, rep_j, deltas, kind_list, betas, fields, sweeps, chi2s = [], [], [], [], [], [], [], []
    rejected = {k: 0 for k in kinds}

    t_start = time.time()
    while len(rep_u) < num_samples:
        idx = len(rep_u)
        kind = kinds[idx % len(kinds)]
        delta = _sample_delta(idx, gen, ood=ood)
        beta_prof, field_prof = sample_inhomogeneous_profiles(
            length=cfg["length"], kind=kind, generator=gen, dtype=torch.float32
        )
        u_reps, j_reps, report = _simulate_profile(beta_prof, field_prof, delta, cfg, device, sim_gen)
        if u_reps is None:
            rejected[kind] += 1
            print(
                f"[{label}] rejected delta={delta:.2f} ({kind}): chi2/dof={report.chi2_per_dof:.2f} "
                f"after {report.sweeps} sweeps"
            )
            continue

        rep_u.append(u_reps)
        rep_j.append(j_reps)
        deltas.append(delta)
        kind_list.append(kind)
        betas.append(beta_prof)
        fields.append(field_prof)
        sweeps.append(report.sweeps)
        chi2s.append(report.chi2_per_dof)

        i = len(rep_u)
        if i % max(1, num_samples // 10) == 0 or i == num_samples:
            traj = u_reps.mean(dim=0)
            drift = (traj[-1].mean(dim=-1) - traj[0].mean(dim=-1)).abs()
            print(
                f"[{label} {i:3d}/{num_samples}] delta={delta:.2f} ({kind:11s}) | sweeps={report.sweeps:4d} "
                f"chi2/dof={report.chi2_per_dof:.2f} | |d<m^z>|={drift[0]:.1e} |d<e>|={drift[1]:.1e} | "
                f"{time.time() - t_start:.1f}s"
            )

    replica_trajs = torch.stack(rep_u, dim=0)
    replica_fluxes = torch.stack(rep_j, dim=0)
    return {
        "trajectories": replica_trajs.mean(dim=1),
        "replica_trajectories": replica_trajs,
        "fluxes": replica_fluxes.mean(dim=1),
        "replica_fluxes": replica_fluxes,
        "deltas": torch.tensor(deltas, dtype=torch.float32),
        "kinds": kind_list,
        "beta_profiles": torch.stack(betas, dim=0),
        "field_profiles": torch.stack(fields, dim=0),
        "gibbs_sweeps": torch.tensor(sweeps, dtype=torch.int64),
        "equilibration_chi2": torch.tensor(chi2s, dtype=torch.float32),
        "num_rejected": rejected,
        **_metadata(cfg),
    }


def generate_canonical_benchmarks(cfg: dict, device: torch.device, seed: int = 9999) -> dict:
    """
    Four physics benchmarks (2x ensemble size):
      - Three small-amplitude linear-response spin pulses (dB = 0.15 << T) at delta = 0.7, 1.0, 2.0
      - One large-amplitude coupled spin-temperature domain wall at delta = 1.6
    """
    length = cfg["length"]
    bench_cfg = dict(cfg, num_chains=2 * cfg["num_chains"])
    sim_gen = torch.Generator(device=device).manual_seed(seed)

    theta = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / length), length)
    bump = torch.exp((torch.cos(theta - math.pi) - 1.0) / (0.28 ** 2))
    wall = torch.tanh(torch.cos(theta - math.pi) / 0.22)

    specs = [
        ("linear_easy_plane", 0.7, torch.full_like(theta, 1.8), 0.15 * bump),
        ("linear_isotropic", 1.0, torch.full_like(theta, 1.8), 0.15 * bump),
        ("linear_easy_axis", 2.0, torch.full_like(theta, 1.2), 0.15 * bump),
        ("nonlinear_domain_wall", 1.6, 1.2 + 0.8 * wall, 1.8 * wall),
    ]

    trajs, rep_trajs, fluxes, rep_fluxes, deltas, reports = {}, {}, {}, {}, {}, {}
    for name, delta, beta_prof, field_prof in specs:
        u_reps, j_reps, report = _simulate_profile(beta_prof, field_prof, delta, bench_cfg, device, sim_gen)
        if u_reps is None:
            raise RuntimeError(
                f"Benchmark '{name}' failed to equilibrate (chi2/dof={report.chi2_per_dof:.2f} "
                f"after {report.sweeps} sweeps)."
            )
        trajs[name] = u_reps.mean(dim=0)
        rep_trajs[name] = u_reps
        fluxes[name] = j_reps.mean(dim=0)
        rep_fluxes[name] = j_reps
        deltas[name] = float(delta)
        reports[name] = {"sweeps": report.sweeps, "chi2_per_dof": report.chi2_per_dof}
        print(f"[Benchmark] '{name}' (delta={delta}) | sweeps={report.sweeps} chi2/dof={report.chi2_per_dof:.2f}")

    return {
        "trajectories": trajs,
        "replica_trajectories": rep_trajs,
        "fluxes": fluxes,
        "replica_fluxes": rep_fluxes,
        "deltas": deltas,
        "equilibration": reports,
        **_metadata(bench_cfg),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate XXZ hydrodynamic datasets.")
    parser.add_argument("--smoke-test", action="store_true", help="Fast CPU check.")
    parser.add_argument("--out-dir", type=str, default="data")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running data generation on device: {device}")

    if args.smoke_test:
        cfg = dict(
            n_train=6, n_val=3, n_test=3, n_ood=4,
            length=32, block_size=2, num_chains=256, num_replicas=2,
            min_sweeps=200, max_sweeps=800, check_every=200, chi2_tol=2.0,
            dt=0.05, steps_per_snapshot=5, num_snapshots=16,
        )
    else:
        cfg = dict(
            n_train=140, n_val=30, n_test=30, n_ood=30,
            length=128, block_size=2, num_chains=16384, num_replicas=2,
            min_sweeps=400, max_sweeps=4000, check_every=400, chi2_tol=2.0,
            dt=0.05, steps_per_snapshot=10, num_snapshots=80,
        )

    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    splits = {
        "train": generate_split(cfg["n_train"], cfg, seed=101, device=device, label="Train", ood=False),
        "val": generate_split(cfg["n_val"], cfg, seed=202, device=device, label="Val  ", ood=False),
        "test": generate_split(cfg["n_test"], cfg, seed=303, device=device, label="Test ", ood=False),
        "ood_test": generate_split(cfg["n_ood"], cfg, seed=404, device=device, label="OOD  ", ood=True),
    }
    bench = generate_canonical_benchmarks(cfg, device=device)

    for name, blob in splits.items():
        torch.save(blob, out_dir / f"{name}.pt")
        print(f"{name}: kept {len(blob['kinds'])}, rejected {blob['num_rejected']}")
    torch.save(bench, out_dir / "benchmarks.pt")
    print(f"\nSaved all datasets to: {out_dir} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
