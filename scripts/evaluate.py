"""
Evaluate trained neural operators and PDE baselines on in-distribution, OOD, and canonical
benchmark splits, and run Onsager / Green-Kubo consistency, closure-gap, dispersion, and runtime
diagnostics.

Usage:
    python scripts/evaluate.py --smoke-test
    python scripts/evaluate.py
"""

from __future__ import annotations
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.diagnostics import estimate_green_kubo, linearized_dispersion, onsager_consistency_metrics
from src.losses import conservation_drift, ensemble_noise_floor
from src.models import LinearFickBaseline, build_model
from src.simulator import evolve


def _discover_checkpoints(ckpt_dir: Path) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for path in sorted(ckpt_dir.glob("*_s*_best.pt")):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        key = f"{payload['model_type']}_M{payload['history_steps']}"
        payload["_path"] = str(path)
        grouped[key].append(payload)
    return dict(grouped)


def _load_model(payload: dict, device: torch.device) -> torch.nn.Module:
    model = build_model(payload["model_type"], **payload["model_config"]).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def _eval_split_model(
    model: torch.nn.Module,
    history_steps: int,
    trajs: torch.Tensor,
    deltas: torch.Tensor,
    t_start: int,
    device: torch.device,
) -> dict[str, float | np.ndarray]:
    u_all = trajs.to(device).float()
    d_all = deltas.to(device).float()
    init_hist = u_all[:, t_start - history_steps : t_start]
    gt = u_all[:, t_start:]
    preds = model.rollout(init_hist, d_all, steps=gt.shape[1])

    sq_err = (preds - gt) ** 2
    per_ch = sq_err.mean(dim=(0, 1, 3)).cpu()
    per_traj = sq_err.mean(dim=(1, 2, 3)).cpu().numpy()
    drift = conservation_drift(preds, init_hist[:, -1]).item()
    return {
        "mse_mz": float(per_ch[0].item()),
        "mse_e": float(per_ch[1].item()),
        "mse_mean": float(per_ch.mean().item()),
        "max_drift": float(drift),
        "per_traj_mse": per_traj,
    }


def _aggregate_seeds(seed_runs: list[dict]) -> dict[str, float]:
    out: dict[str, float] = {"n_seeds": len(seed_runs)}
    for k in ("mse_mz", "mse_e", "mse_mean", "max_drift"):
        vals = np.array([r[k] for r in seed_runs], dtype=np.float64)
        out[f"{k}_mean"] = float(vals.mean())
        out[f"{k}_std"] = float(vals.std(ddof=0))
    return out


def _split_baselines_and_models(
    split_blob: dict,
    fick: LinearFickBaseline,
    ckpt_groups: dict[str, list[dict]],
    t_start: int,
    device: torch.device,
) -> tuple[dict[str, dict], dict[str, np.ndarray]]:
    trajs = split_blob["trajectories"].float()
    deltas = split_blob["deltas"].float()
    gt = trajs[:, t_start:]
    persist_pred = trajs[:, t_start - 1 : t_start].expand_as(gt)
    persist_ch = ((persist_pred - gt) ** 2).mean(dim=(0, 1, 3))

    floor_ch = ensemble_noise_floor(split_blob["replica_trajectories"][:, :, t_start:])

    summary: dict[str, dict] = {
        "noise_floor": {
            "n_seeds": 0,
            "mse_mz_mean": float(floor_ch[0].item()), "mse_mz_std": 0.0,
            "mse_e_mean": float(floor_ch[1].item()), "mse_e_std": 0.0,
            "mse_mean_mean": float(floor_ch.mean().item()), "mse_mean_std": 0.0,
            "max_drift_mean": 0.0, "max_drift_std": 0.0,
        },
        "persistence": {
            "n_seeds": 0,
            "mse_mz_mean": float(persist_ch[0].item()), "mse_mz_std": 0.0,
            "mse_e_mean": float(persist_ch[1].item()), "mse_e_std": 0.0,
            "mse_mean_mean": float(persist_ch.mean().item()), "mse_mean_std": 0.0,
            "max_drift_mean": 0.0, "max_drift_std": 0.0,
        },
    }

    fick_res = _eval_split_model(fick, 1, trajs, deltas, t_start, device)
    summary["linear_fick"] = _aggregate_seeds([fick_res])

    per_traj_by_group: dict[str, np.ndarray] = {}
    for name, payloads in ckpt_groups.items():
        runs = []
        for p in payloads:
            m = _load_model(p, device)
            runs.append(_eval_split_model(m, int(p["history_steps"]), trajs, deltas, t_start, device))
        summary[name] = _aggregate_seeds(runs)
        per_traj_by_group[name] = np.mean([r["per_traj_mse"] for r in runs], axis=0)

    return summary, per_traj_by_group


def _ring_pulse_variance_growth(mz_traj: torch.Tensor, dx_macro: float) -> np.ndarray:
    """
    Periodic variance growth Delta sigma^2(t) = -(L^2 / 2 pi^2) ln(a_1(t) / a_1(0)) from the
    fundamental cosine mode centered on the pulse at x = L / 2. Exact 2 D t for 1D ring diffusion
    with zero periodic wrap-around bias.
    """
    nx = mz_traj.shape[-1]
    ring_len = nx * dx_macro
    theta = torch.linspace(0.0, 2.0 * math.pi, nx + 1, dtype=torch.float64)[:-1] + math.pi / nx
    cos_mode = torch.cos(theta - math.pi)  # (Nx,)
    amp = (mz_traj.double().cpu() * cos_mode).mean(dim=-1)
    ratio = torch.clamp(amp / torch.clamp(amp[0], min=1e-12), min=1e-6)
    return (-(ring_len ** 2) / (2.0 * math.pi * math.pi) * torch.log(ratio)).numpy()


@torch.no_grad()
def _evaluate_benchmarks(
    bench_blob: dict,
    fick: LinearFickBaseline,
    ckpt_groups: dict[str, list[dict]],
    t_start: int,
    device: torch.device,
) -> tuple[dict[str, dict], dict[str, dict[str, np.ndarray]]]:
    """Evaluate all models and baselines on every benchmark in `benchmarks.pt` and extract pulse widths."""
    dx_macro = float(bench_blob["dx_macro"])
    bench_summary: dict[str, dict] = {}
    spreading_curves: dict[str, dict[str, np.ndarray]] = {}

    for bname, traj in bench_blob["trajectories"].items():
        delta = float(bench_blob["deltas"][bname])
        u_b = traj.unsqueeze(0).float()               # (1, T, 2, Nx)
        d_b = torch.tensor([delta], dtype=torch.float32)
        reps_b = bench_blob["replica_trajectories"][bname].unsqueeze(0)  # (1, R, T, 2, Nx)

        gt = u_b[:, t_start:]
        persist_ch = ((u_b[:, t_start - 1 : t_start].expand_as(gt) - gt) ** 2).mean(dim=(0, 1, 3))
        floor_ch = ensemble_noise_floor(reps_b[:, :, t_start:])

        entry: dict[str, object] = {
            "delta": delta,
            "noise_floor_mean": float(floor_ch.mean().item()),
            "persistence_mean": float(persist_ch.mean().item()),
            "linear_fick_mean": float(_eval_split_model(fick, 1, u_b, d_b, t_start, device)["mse_mean"]),
        }

        curves: dict[str, np.ndarray] = {}
        if bname.startswith("linear_"):
            curves["mc_truth"] = _ring_pulse_variance_growth(traj[t_start - 1 :, 0], dx_macro)
            fick_roll = fick.rollout(u_b[:, t_start - 1 : t_start].to(device), d_b.to(device), steps=gt.shape[1])[0, :, 0].cpu()
            curves["linear_fick"] = _ring_pulse_variance_growth(
                torch.cat([traj[t_start - 1 : t_start, 0], fick_roll], dim=0), dx_macro
            )

        for mname, payloads in ckpt_groups.items():
            runs = []
            m_curves = []
            for p in payloads:
                model = _load_model(p, device)
                m_steps = int(p["history_steps"])
                runs.append(_eval_split_model(model, m_steps, u_b, d_b, t_start, device))
                if bname.startswith("linear_"):
                    pred_mz = model.rollout(
                        u_b[:, t_start - m_steps : t_start].to(device), d_b.to(device), steps=gt.shape[1]
                    )[0, :, 0].cpu()
                    m_curves.append(_ring_pulse_variance_growth(
                        torch.cat([traj[t_start - 1 : t_start, 0], pred_mz], dim=0), dx_macro
                    ))
            agg = _aggregate_seeds(runs)
            entry[f"{mname}_mean"] = agg["mse_mean_mean"]
            entry[f"{mname}_std"] = agg["mse_mean_std"]
            if m_curves:
                curves[mname] = np.mean(m_curves, axis=0)

        bench_summary[bname] = entry
        if curves:
            spreading_curves[bname] = curves

    return bench_summary, spreading_curves


def _format_markdown_table(split_name: str, summary: dict[str, dict]) -> str:
    lines = [
        f"### {split_name}",
        "| Model | Seeds | MSE ($m^z$) | MSE ($e$) | Mean MSE | Max $|\\Delta\\langle u\\rangle|$ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, s in summary.items():
        if s["n_seeds"] <= 1:
            mz_str = f"{s['mse_mz_mean']:.3e}"
            e_str = f"{s['mse_e_mean']:.3e}"
            m_str = f"{s['mse_mean_mean']:.3e}"
        else:
            mz_str = f"{s['mse_mz_mean']:.3e} ± {s['mse_mz_std']:.1e}"
            e_str = f"{s['mse_e_mean']:.3e} ± {s['mse_e_std']:.1e}"
            m_str = f"{s['mse_mean_mean']:.3e} ± {s['mse_mean_std']:.1e}"
        lines.append(
            f"| `{name}` | {s['n_seeds'] or '-'} | {mz_str} | {e_str} | {m_str} | {s['max_drift_mean']:.2e} |"
        )
    return "\n".join(lines)


def _format_benchmark_table(bench_summary: dict[str, dict], model_keys: list[str]) -> str:
    cols = ["noise_floor", "persistence", "linear_fick"] + model_keys
    header = "| Benchmark ($\\Delta$) | " + " | ".join(f"`{c}`" for c in cols) + " |"
    sep = "|---|" + "|".join("---:" for _ in cols) + "|"
    lines = ["### Canonical Physics Benchmarks (Mean MSE)", header, sep]
    for bname, info in bench_summary.items():
        cells = [f"`{bname}` ({info['delta']:.1f})"]
        for c in cols:
            val = info.get(f"{c}_mean")
            cells.append(f"{val:.3e}" if val is not None else "-")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


@torch.no_grad()
def _run_onsager_and_dispersion(
    ckpt_groups: dict[str, list[dict]],
    fig_dir: Path,
    test_blob: dict,
    bench_blob: dict,
    spreading_curves: dict[str, dict[str, np.ndarray]],
    fick: LinearFickBaseline,
    t_start: int,
    device: torch.device,
    smoke_test: bool,
) -> dict:
    lattice_size = int(test_blob["lattice_size"])
    nx_data = int(test_blob["trajectories"].shape[-1])

    states = [
        ("easy_plane", 1.2, 0.4, 0.75),
        ("isotropic", 1.2, 0.4, 1.00),
        ("easy_axis", 1.2, 0.4, 1.80),
    ]
    gk_cfg = (
        dict(length=lattice_size, num_chains=512, num_replicas=4, dt=0.05, t_max=4.0, run_factor=3)
        if smoke_test
        else dict(length=lattice_size, num_chains=4096, num_replicas=4, dt=0.05, t_max=15.0, run_factor=3)
    )

    onsager_report: dict[str, dict] = {}
    gk_results: dict[str, dict] = {}
    for i, (label, beta, field, delta) in enumerate(states):
        gk = estimate_green_kubo(beta=beta, field=field, delta=delta, device=device, seed=500 + i, **gk_cfg)
        gk_results[label] = gk
        entry: dict[str, object] = {
            "beta": beta, "field": field, "delta": delta,
            "D_gk": gk["D"].tolist(), "D_gk_se": gk["D_se"].tolist(),
        }
        for mname in ("flux_M1", "local_M1", "flux_M4"):
            if mname not in ckpt_groups:
                continue
            d_list, z_list, m_metrics = [], [], []
            for p in ckpt_groups[mname]:
                model = _load_model(p, device)
                nx_model = int(p.get("nx_macro", nx_data))
                disp = linearized_dispersion(model, gk["u0"], delta, nx=nx_model)
                d_list.append(disp["D_eff"].numpy())
                z_list.append(float(disp["z_eff_lowk"].item()))
                m_metrics.append(onsager_consistency_metrics(disp["D_eff"], gk["chi"], gk["D"]))
            d_arr = np.stack(d_list, axis=0)
            entry[mname] = {
                "D_eff_mean": d_arr.mean(axis=0).tolist(),
                "D_eff_std": d_arr.std(axis=0).tolist(),
                "z_eff_mean": float(np.nanmean(z_list)),
                "reciprocity_rel_err_mean": float(np.mean([x["reciprocity_rel_err"] for x in m_metrics])),
                "min_sym_eig_L_mean": float(np.mean([x["min_sym_eig_L"] for x in m_metrics])),
                "gk_rel_err_mean": float(np.mean([x["gk_rel_err"] for x in m_metrics])),
            }
        onsager_report[label] = entry

    # Figure 1: Onsager / Green-Kubo consistency bar comparison
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.6), sharey=False)
    comp_labels = ["$D_{mm}$", "$D_{me}$", "$D_{em}$", "$D_{ee}$"]
    x = np.arange(4)
    for ax, (label, _, _, delta) in zip(axes, states):
        gk = gk_results[label]
        ax.bar(x - 0.24, gk["D"].reshape(-1).numpy(), width=0.18, yerr=gk["D_se"].reshape(-1).numpy(),
               label="Green-Kubo (eq.)", capsize=2.5)
        offset = -0.06
        for mname, display in (("flux_M1", "Flux FNO (M=1)"), ("flux_M4", "Flux FNO (M=4)"), ("local_M1", "Local MLP (M=1)")):
            if mname in onsager_report[label]:
                info = onsager_report[label][mname]
                ax.bar(
                    x + offset,
                    np.array(info["D_eff_mean"]).reshape(-1),
                    width=0.18,
                    yerr=np.array(info["D_eff_std"]).reshape(-1),
                    label=display,
                    capsize=2.5,
                )
                offset += 0.18
        ax.axhline(0.0, color="k", lw=0.6)
        ax.set_xticks(x, comp_labels)
        ax.set_title(f"{label.replace('_', ' ').title()} ($\\Delta={delta}$)")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Diffusivity matrix entries")
    axes[0].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "onsager_consistency.png", dpi=160)
    plt.close(fig)

    # Figure 2: 3-panel (1) Linearized omega(k), (2) Linear-response pulse spreading, (3) Nonlinear wall
    fig, (ax_disp, ax_lin, ax_wall) = plt.subplots(1, 3, figsize=(15.0, 4.2))
    target_group = "flux_M1" if "flux_M1" in ckpt_groups else next(iter(ckpt_groups), None)
    if target_group is not None:
        p0 = ckpt_groups[target_group][0]
        model0 = _load_model(p0, device)
        nx_m0 = int(p0.get("nx_macro", nx_data))
        for label, _, _, delta in states:
            disp = linearized_dispersion(model0, gk_results[label]["u0"], delta, nx=nx_m0)
            k_eff = disp["k_eff"].numpy()
            re_w = np.maximum(disp["omega"][:, 0].real.numpy(), 1e-8)
            ax_disp.loglog(
                k_eff, re_w, "o-", ms=3.5,
                label=f"$\\Delta={delta}$ ($z_{{\\mathrm{{eff}}}}={disp['z_eff_lowk'].item():.2f}$)",
            )
        k_ref = np.geomspace(float(k_eff[0]), float(k_eff[min(5, len(k_eff) - 1)]), 20)
        ax_disp.loglog(k_ref, 0.25 * (k_ref ** 2), "k--", lw=1.0, label="$k^2$ (diffusive)")
        ax_disp.set_xlabel("Effective wavenumber $\\tilde{k}$")
        ax_disp.set_ylabel("$\\mathrm{Re}\\,\\omega_{\\mathrm{slow}}(k)$")
        ax_disp.set_title(f"Linearized Dispersion ({target_group}, $N_x={nx_m0}$)")
        ax_disp.legend(frameon=False, fontsize=7.5)
        ax_disp.grid(alpha=0.25, which="both")

    dt_macro = float(bench_blob["dt_macro"])
    colors = {"linear_easy_plane": "tab:blue", "linear_isotropic": "tab:orange", "linear_easy_axis": "tab:green"}
    for bname, curves in spreading_curves.items():
        c = colors.get(bname, "tab:gray")
        delta_b = bench_blob["deltas"][bname]
        ts = np.arange(len(curves["mc_truth"])) * dt_macro
        ax_lin.plot(ts, curves["mc_truth"], "-", color=c, lw=1.7, label=f"MC $\\Delta={delta_b}$")
        if "flux_M1" in curves:
            ax_lin.plot(ts, curves["flux_M1"], "--", color=c, lw=1.2)
        if "flux_M4" in curves:
            ax_lin.plot(ts, curves["flux_M4"], ":", color=c, lw=1.3)
    ax_lin.set_xlabel("Time $t - t_0$")
    ax_lin.set_ylabel("Pulse variance growth $\\Delta\\sigma^2(t)$")
    ax_lin.set_title("Linear-Response Pulses (solid MC, -- M=1, : M=4)")
    ax_lin.legend(frameon=False, fontsize=7.5)
    ax_lin.grid(alpha=0.25)

    if "nonlinear_domain_wall" in bench_blob["trajectories"]:
        gt_wall = bench_blob["trajectories"]["nonlinear_domain_wall"].float()
        delta_w = float(bench_blob["deltas"]["nonlinear_domain_wall"])
        nx_b = gt_wall.shape[-1]
        xs = np.arange(nx_b) * float(bench_blob["dx_macro"])
        ax_wall.plot(xs, gt_wall[t_start - 1, 0].numpy(), "k:", lw=1.1, label="$m^z(x, t_0)$")
        ax_wall.plot(xs, gt_wall[-1, 0].numpy(), "k-", lw=1.8, label="MC truth $m^z(x, T)$")

        fick_pred = fick.rollout(
            gt_wall[t_start - 1 : t_start].unsqueeze(0).to(device), delta_w, steps=gt_wall.shape[0] - t_start
        )[0, -1, 0].cpu()
        ax_wall.plot(xs, fick_pred.numpy(), "--", lw=1.3, label="Linear Fick")
        if target_group is not None:
            m_steps = int(ckpt_groups[target_group][0]["history_steps"])
            m_pred = model0.rollout(
                gt_wall[t_start - m_steps : t_start].unsqueeze(0).to(device),
                delta_w,
                steps=gt_wall.shape[0] - t_start,
            )[0, -1, 0].cpu()
            ax_wall.plot(xs, m_pred.numpy(), "-", lw=1.4, label=target_group)
        ax_wall.set_xlabel("Position $x$")
        ax_wall.set_ylabel("$m^z(x, T)$")
        ax_wall.set_title(f"Nonlinear Domain Wall ($\\Delta={delta_w}$)")
        ax_wall.legend(frameon=False, fontsize=7.5)
        ax_wall.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(fig_dir / "dispersion_and_benchmarks.png", dpi=160)
    plt.close(fig)

    return onsager_report


def _plot_closure_map(
    test_blob: dict,
    ood_blob: dict,
    test_traj_err: dict[str, np.ndarray],
    ood_traj_err: dict[str, np.ndarray],
    noise_floor_scalar: float,
    fig_dir: Path,
) -> None:
    deltas = np.concatenate([test_blob["deltas"].numpy(), ood_blob["deltas"].numpy()])
    mean_betas = np.concatenate([
        test_blob["beta_profiles"].mean(dim=-1).numpy(),
        ood_blob["beta_profiles"].mean(dim=-1).numpy(),
    ])

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    if "flux_M1" in test_traj_err and "flux_M4" in test_traj_err:
        e1 = np.concatenate([test_traj_err["flux_M1"], ood_traj_err["flux_M1"]])
        e4 = np.concatenate([test_traj_err["flux_M4"], ood_traj_err["flux_M4"]])
        metric = (e1 - e4) / max(noise_floor_scalar, 1e-12)
        sc = ax.scatter(deltas, mean_betas, c=metric, cmap="coolwarm", s=55, edgecolors="k", lw=0.4)
        fig.colorbar(sc, ax=ax, label="$(\\mathrm{MSE}_{M=1} - \\mathrm{MSE}_{M=4}) / \\sigma_{\\mathrm{MC}}^2$")
        ax.set_title("Memory Improvement Across $(\\Delta, \\bar{\\beta})$")
    elif test_traj_err:
        first_key = next(iter(test_traj_err))
        err = np.concatenate([test_traj_err[first_key], ood_traj_err[first_key]]) / max(noise_floor_scalar, 1e-12)
        sc = ax.scatter(deltas, mean_betas, c=np.log10(np.maximum(err, 1e-3)), cmap="viridis", s=55, edgecolors="k", lw=0.4)
        fig.colorbar(sc, ax=ax, label=f"$\\log_{{10}}(\\mathrm{{MSE}}_{{{first_key}}} / \\sigma_{{\\mathrm{{MC}}}}^2)$")
        ax.set_title(f"Normalized Rollout Error ({first_key})")

    id_low, id_high = test_blob.get("id_delta_range", [0.6, 2.2])
    ax.axvline(id_low, color="gray", ls="--", lw=0.9, label="OOD boundary")
    ax.axvline(id_high, color="gray", ls="--", lw=0.9)
    ax.axvline(1.0, color="tab:red", ls=":", lw=1.0, label="Isotropic $\\Delta=1$")
    ax.set_xlabel("Anisotropy $\\Delta$")
    ax.set_ylabel("Spatial mean inverse temperature $\\bar{\\beta}$")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "closure_gap_map.png", dpi=160)
    plt.close(fig)


@torch.no_grad()
def _benchmark_runtimes(
    test_blob: dict,
    fick: LinearFickBaseline,
    ckpt_groups: dict[str, list[dict]],
    horizon: int,
    device: torch.device,
    smoke_test: bool,
) -> dict[str, float]:
    length = int(test_blob["lattice_size"])
    nx = length // int(test_blob["block_size"])
    num_chains = 256 if smoke_test else int(test_blob["num_chains"])
    steps_per_snap = 5 if smoke_test else 10

    raw = torch.randn((num_chains, length, 3), device=device)
    spins = raw / torch.linalg.norm(raw, dim=-1, keepdim=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    evolve(spins, delta=1.4, dt=0.05, steps_per_snapshot=steps_per_snap, num_snapshots=horizon)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_micro = time.perf_counter() - t0

    u_init = torch.randn((1, 1, 2, nx), device=device)
    fick_d = fick.to(device)
    fick_d.rollout(u_init, 1.4, steps=2)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        fick_d.rollout(u_init, 1.4, steps=horizon)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_pde = (time.perf_counter() - t0) / 10.0

    out = {"microscopic_mc_sec": t_micro, "fvm_pde_sec": t_pde}
    target_group = "flux_M1" if "flux_M1" in ckpt_groups else next(iter(ckpt_groups), None)
    if target_group is not None:
        p = ckpt_groups[target_group][0]
        model = _load_model(p, device)
        m_steps = int(p["history_steps"])
        h_init = torch.randn((1, m_steps, 2, nx), device=device)
        model.rollout(h_init, 1.4, steps=2)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            model.rollout(h_init, 1.4, steps=horizon)
        if device.type == "cuda":
            torch.cuda.synchronize()
        out[f"{target_group}_sec"] = (time.perf_counter() - t0) / 10.0
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate XXZ neural hydrodynamics models and baselines.")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--fig-dir", type=str, default="figures")
    parser.add_argument("--smoke-test", action="store_true", help="Fast CPU check; writes to checkpoints/smoke_eval.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = PROJECT_ROOT / args.data_dir
    ckpt_dir = PROJECT_ROOT / args.ckpt_dir
    fig_dir = (ckpt_dir / "smoke_eval") if args.smoke_test else (PROJECT_ROOT / args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    train_blob = torch.load(data_dir / "train.pt", map_location="cpu", weights_only=True)
    test_blob = torch.load(data_dir / "test.pt", map_location="cpu", weights_only=True)
    ood_blob = torch.load(data_dir / "ood_test.pt", map_location="cpu", weights_only=True)
    bench_blob = torch.load(data_dir / "benchmarks.pt", map_location="cpu", weights_only=True)

    ckpt_groups = _discover_checkpoints(ckpt_dir)
    if not ckpt_groups:
        raise FileNotFoundError(f"No `*_s*_best.pt` checkpoints found in {ckpt_dir}. Run scripts/train.py first.")

    max_m = max(int(payloads[0]["history_steps"]) for payloads in ckpt_groups.values())
    t_start = max(1, max_m)
    horizon = int(test_blob["trajectories"].shape[1]) - t_start

    fick = LinearFickBaseline(
        dt_macro=float(train_blob["dt_macro"]), dx_macro=float(train_blob["dx_macro"])
    ).fit(train_blob["trajectories"], train_blob["deltas"], train_blob.get("fluxes")).to(device)

    id_summary, id_traj_err = _split_baselines_and_models(test_blob, fick, ckpt_groups, t_start, device)
    ood_summary, ood_traj_err = _split_baselines_and_models(ood_blob, fick, ckpt_groups, t_start, device)
    bench_summary, spreading_curves = _evaluate_benchmarks(bench_blob, fick, ckpt_groups, t_start, device)

    print(_format_markdown_table(f"In-Distribution Test (delta in [0.6, 2.2], horizon={horizon})", id_summary))
    print()
    print(_format_markdown_table(f"Out-of-Distribution Test (delta in [0.5, 0.6) U (2.2, 2.5], horizon={horizon})", ood_summary))
    print()
    print(_format_benchmark_table(bench_summary, list(ckpt_groups.keys())))

    _plot_closure_map(
        test_blob, ood_blob, id_traj_err, ood_traj_err,
        id_summary["noise_floor"]["mse_mean_mean"], fig_dir,
    )
    onsager_report = _run_onsager_and_dispersion(
        ckpt_groups, fig_dir, test_blob, bench_blob, spreading_curves,
        fick, t_start, device, smoke_test=args.smoke_test,
    )
    runtimes = _benchmark_runtimes(test_blob, fick, ckpt_groups, horizon, device, smoke_test=args.smoke_test)

    print("\n### Single-Trajectory Wall-Clock Runtime")
    for k, v in runtimes.items():
        print(f"  {k:22s}: {v * 1e3:8.2f} ms")

    out_json = (fig_dir / "evaluation_summary.json") if args.smoke_test else (ckpt_dir / "evaluation_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "smoke_test": bool(args.smoke_test),
                "device": str(device),
                "horizon_steps": horizon,
                "in_distribution_test": id_summary,
                "ood_test": ood_summary,
                "benchmarks": bench_summary,
                "onsager_consistency": onsager_report,
                "runtimes_sec": runtimes,
            },
            f,
            indent=2,
        )
    print(f"\nSaved figures to {fig_dir} and summary JSON to {out_json}")


if __name__ == "__main__":
    main()
