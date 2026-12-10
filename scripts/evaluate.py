"""
Evaluate trained neural operators and PDE baselines on in-distribution, OOD, and canonical
benchmark splits, and run Onsager / Green-Kubo consistency, closure-gap, dispersion, learning-curve,
passivity, extended-horizon stability, and runtime diagnostics.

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

from src.diagnostics import (
    estimate_green_kubo,
    linearized_dispersion,
    onsager_consistency_metrics,
    scan_state_space_passivity,
)
from src.losses import (
    conservation_drift,
    cross_replica_target_noise_floor,
    ensemble_noise_floor,
    leave_one_out_replica_targets,
)
from src.models import GreenKuboPDEBaseline, LinearFickBaseline, build_model
from src.simulator import evolve
from src.thermo import local_gibbs_expectations, sample_equilibrated_local_gibbs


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


def _sample_std(vals: np.ndarray, axis: int | None = None) -> np.ndarray | float:
    n = vals.shape[0] if axis == 0 else vals.size
    ddof = 1 if n > 1 else 0
    res = vals.std(axis=axis, ddof=ddof)
    return float(res) if axis is None else res


def _bootstrap_ci95(vals: np.ndarray, stat_fn, rng: np.random.Generator, n_boot: int = 10_000) -> list[float]:
    n = vals.shape[0]
    if n <= 1:
        v = float(stat_fn(vals, axis=0))
        return [v, v]
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_stats = stat_fn(vals[idx], axis=1)
    return [float(np.percentile(boot_stats, 2.5)), float(np.percentile(boot_stats, 97.5))]


def _exact_sign_test_p(n_wins: int, n_losses: int) -> float:
    n_eff = n_wins + n_losses
    if n_eff == 0:
        return 1.0
    k_min = min(n_wins, n_losses)
    p_one = sum(math.comb(n_eff, k) for k in range(k_min + 1)) * (0.5 ** n_eff)
    return float(min(1.0, 2.0 * p_one))


@torch.no_grad()
def _eval_split_model(
    model: torch.nn.Module,
    history_steps: int,
    trajs: torch.Tensor,
    deltas: torch.Tensor,
    t_start: int,
    device: torch.device,
    gt_fluxes: torch.Tensor | None = None,
    replica_trajs: torch.Tensor | None = None,
    replica_fluxes: torch.Tensor | None = None,
) -> dict[str, float | None | np.ndarray]:
    u_all = trajs.to(device).float()
    d_all = deltas.to(device).float()
    init_hist = u_all[:, t_start - history_steps : t_start]
    gt = u_all[:, t_start:]
    preds_same, pred_flux_same = model.rollout(init_hist, d_all, steps=gt.shape[1], return_fluxes=True)
    same_sq_err = (preds_same - gt) ** 2
    same_ensemble_mse_mean = float(same_sq_err.mean().item())

    if replica_trajs is not None and replica_trajs.shape[1] >= 2:
        num_reps = replica_trajs.shape[1]
        target_u_other = leave_one_out_replica_targets(replica_trajs)[:, :, t_start:].to(device).float()
        target_j_other = (
            leave_one_out_replica_targets(replica_fluxes)[:, :, t_start - 1 :].to(device).float()
            if replica_fluxes is not None
            else None
        )
        sq_err_acc = None
        j_err_acc = None
        drift = 0.0
        for r in range(num_reps):
            rep_hist = replica_trajs[:, r, t_start - history_steps : t_start].to(device).float()
            preds_r, pred_flux_r = model.rollout(rep_hist, d_all, steps=gt.shape[1], return_fluxes=True)
            drift = max(drift, conservation_drift(preds_r, rep_hist[:, -1]).item())
            se_r = (preds_r - target_u_other[:, r]) ** 2
            sq_err_acc = se_r if sq_err_acc is None else (sq_err_acc + se_r)
            if target_j_other is not None and pred_flux_r is not None:
                je_r = (pred_flux_r - target_j_other[:, r]) ** 2
                j_err_acc = je_r if j_err_acc is None else (j_err_acc + je_r)
        sq_err = sq_err_acc / float(num_reps)
        j_err = (j_err_acc / float(num_reps)) if j_err_acc is not None else None
    else:
        sq_err = same_sq_err
        drift = conservation_drift(preds_same, init_hist[:, -1]).item()
        j_err = (
            (pred_flux_same - gt_fluxes.to(device).float()) ** 2
            if (gt_fluxes is not None and pred_flux_same is not None)
            else None
        )

    per_ch = sq_err.mean(dim=(0, 1, 3)).cpu()
    per_traj = sq_err.mean(dim=(1, 2, 3)).cpu().numpy()

    flux_mz = flux_e = flux_mean = None
    if j_err is not None:
        j_ch = j_err.mean(dim=(0, 1, 3)).cpu()
        flux_mz = float(j_ch[0].item())
        flux_e = float(j_ch[1].item())
        flux_mean = float(j_ch.mean().item())

    return {
        "mse_mz": float(per_ch[0].item()),
        "mse_e": float(per_ch[1].item()),
        "mse_mean": float(per_ch.mean().item()),
        "mse_median": float(np.median(per_traj)),
        "mse_iqr": float(np.percentile(per_traj, 75) - np.percentile(per_traj, 25)),
        "same_ensemble_mse_mean": same_ensemble_mse_mean,
        "max_drift": float(drift),
        "flux_mse_mz": flux_mz,
        "flux_mse_e": flux_e,
        "flux_mse_mean": flux_mean,
        "per_traj_mse": per_traj,
    }


def _aggregate_seeds(seed_runs: list[dict], floor_mean: float | None = None) -> dict[str, object]:
    out: dict[str, object] = {"n_seeds": len(seed_runs)}
    for k in ("mse_mz", "mse_e", "mse_mean", "mse_median", "mse_iqr", "same_ensemble_mse_mean", "max_drift"):
        vals = np.array([r[k] for r in seed_runs], dtype=np.float64)
        out[f"{k}_mean"] = float(vals.mean())
        out[f"{k}_std"] = float(_sample_std(vals))

    if floor_mean is not None:
        out["denoised_mse_mean"] = float(out["mse_mean_mean"]) - float(floor_mean)
        out["denoised_mse_median"] = float(out["mse_median_mean"]) - float(floor_mean)

    mean_traj = np.mean([r["per_traj_mse"] for r in seed_runs], axis=0)
    rng = np.random.default_rng(2026)
    out["traj_mse_mean_ci95"] = _bootstrap_ci95(mean_traj, np.mean, rng)
    out["traj_mse_median_ci95"] = _bootstrap_ci95(mean_traj, np.median, rng)

    for fk in ("flux_mse_mz", "flux_mse_e", "flux_mse_mean"):
        valid = [r[fk] for r in seed_runs if r.get(fk) is not None]
        if valid:
            fvals = np.array(valid, dtype=np.float64)
            out[f"{fk}_mean"] = float(fvals.mean())
            out[f"{fk}_std"] = float(_sample_std(fvals))
        else:
            out[f"{fk}_mean"] = None
            out[f"{fk}_std"] = None
    return out


def _compute_split_diagnostics(
    split_blob: dict,
    per_traj_all: dict[str, np.ndarray],
) -> dict[str, dict]:
    paired: dict[str, dict] = {}
    pairs = [
        ("flux_M4", "flux_M1"),
        ("flux_M1", "stencil_M1"),
        ("stencil_M1", "local_M1"),
        ("local_M4", "local_M1"),
        ("local_M1", "gk_pde"),
        ("flux_M1", "gk_pde"),
        ("flux_M1", "local_M1"),
        ("flux_M1", "projected_M1"),
        ("projected_M1", "unconstrained_M1"),
        ("gk_pde", "linear_fick"),
        ("local_M1", "linear_fick"),
    ]
    rng = np.random.default_rng(2026)
    n_boot = 10_000
    for a, b in pairs:
        if a in per_traj_all and b in per_traj_all:
            ea = np.asarray(per_traj_all[a], dtype=np.float64)
            eb = np.asarray(per_traj_all[b], dtype=np.float64)
            n = len(ea)
            rel_per_traj = (eb - ea) / np.maximum(eb, 1e-15)
            n_wins = int(np.sum(ea < eb))
            n_losses = int(np.sum(ea > eb))

            idx = rng.integers(0, n, size=(n_boot, n))
            ea_b = ea[idx]
            eb_b = eb[idx]
            mean_rel_b = (eb_b.mean(axis=1) - ea_b.mean(axis=1)) / np.maximum(eb_b.mean(axis=1), 1e-15)
            med_eb_b = np.median(eb_b, axis=1)
            med_rel_b = (med_eb_b - np.median(ea_b, axis=1)) / np.maximum(med_eb_b, 1e-15)

            diff = eb - ea
            obs_abs_mean = abs(float(diff.mean()))
            signs = rng.choice((-1.0, 1.0), size=(n_boot, n))
            perm_abs_means = np.abs((signs * diff[None, :]).mean(axis=1))
            perm_p = float((np.sum(perm_abs_means >= obs_abs_mean) + 1.0) / (n_boot + 1.0))

            med_eb = float(np.median(eb))
            paired[f"{a}_vs_{b}"] = {
                "n_trajectories": int(n),
                "a_wins": n_wins,
                "mean_rel_improvement": float((eb.mean() - ea.mean()) / max(float(eb.mean()), 1e-15)),
                "mean_rel_ci95": [float(np.percentile(mean_rel_b, 2.5)), float(np.percentile(mean_rel_b, 97.5))],
                "median_rel_from_medians": float((med_eb - float(np.median(ea))) / max(med_eb, 1e-15)),
                "median_rel_ci95": [float(np.percentile(med_rel_b, 2.5)), float(np.percentile(med_rel_b, 97.5))],
                "median_per_traj_rel_improvement": float(np.median(rel_per_traj)),
                "sign_test_p_value": _exact_sign_test_p(n_wins, n_losses),
                "perm_test_p_value": perm_p,
            }

    by_kind: dict[str, dict[str, float]] = {}
    kinds = split_blob.get("kinds")
    if kinds is not None and len(kinds) == next(iter(per_traj_all.values())).shape[0]:
        kind_arr = np.asarray(kinds)
        for kname in sorted(set(kinds)):
            mask = kind_arr == kname
            by_kind[str(kname)] = {
                mname: float(errs[mask].mean()) for mname, errs in per_traj_all.items()
            }

    return {"paired_comparisons": paired, "by_profile_kind": by_kind}


def _split_baselines_and_models(
    split_blob: dict,
    fick: LinearFickBaseline,
    gk_pde: GreenKuboPDEBaseline | None,
    ckpt_groups: dict[str, list[dict]],
    t_start: int,
    device: torch.device,
) -> tuple[dict[str, dict], dict[str, np.ndarray], dict[str, dict]]:
    trajs = split_blob["trajectories"].float()
    deltas = split_blob["deltas"].float()
    raw_fluxes = split_blob.get("fluxes")
    rep_trajs = split_blob.get("replica_trajectories")
    rep_fluxes = split_blob.get("replica_fluxes")
    gt = trajs[:, t_start:]
    gt_fluxes = raw_fluxes[:, t_start - 1 :].float() if raw_fluxes is not None else None

    same_persist_sq = (trajs[:, t_start - 1 : t_start].expand_as(gt) - gt) ** 2
    same_persist_mse = float(same_persist_sq.mean().item())
    if rep_trajs is not None and rep_trajs.shape[1] >= 2:
        target_u_other = leave_one_out_replica_targets(rep_trajs)[:, :, t_start:].float()
        persist_sq = (rep_trajs[:, :, t_start - 1 : t_start].float().expand_as(target_u_other) - target_u_other) ** 2
        persist_ch = persist_sq.mean(dim=(0, 1, 2, 4))
        persist_traj = persist_sq.mean(dim=(1, 2, 3, 4)).numpy()
        floor_ch = cross_replica_target_noise_floor(rep_trajs[:, :, t_start:])
        same_floor_ch = ensemble_noise_floor(rep_trajs[:, :, t_start:])
        flux_floor_ch = (
            cross_replica_target_noise_floor(rep_fluxes[:, :, t_start - 1 :])
            if rep_fluxes is not None
            else None
        )
        target_j_other = (
            leave_one_out_replica_targets(rep_fluxes)[:, :, t_start - 1 :].float()
            if rep_fluxes is not None
            else None
        )
        zero_flux_ch = (target_j_other ** 2).mean(dim=(0, 1, 2, 4)) if target_j_other is not None else None
    else:
        persist_ch = same_persist_sq.mean(dim=(0, 1, 3))
        persist_traj = same_persist_sq.mean(dim=(1, 2, 3)).numpy()
        floor_ch = torch.zeros(2)
        same_floor_ch = torch.zeros(2)
        flux_floor_ch = None
        zero_flux_ch = (gt_fluxes ** 2).mean(dim=(0, 1, 3)) if gt_fluxes is not None else None

    floor_mean = float(floor_ch.mean().item())
    rng = np.random.default_rng(2026)

    summary: dict[str, dict] = {
        "noise_floor": {
            "n_seeds": 0,
            "mse_mz_mean": float(floor_ch[0].item()), "mse_mz_std": 0.0,
            "mse_e_mean": float(floor_ch[1].item()), "mse_e_std": 0.0,
            "mse_mean_mean": floor_mean, "mse_mean_std": 0.0,
            "mse_median_mean": floor_mean, "mse_median_std": 0.0,
            "mse_iqr_mean": 0.0, "mse_iqr_std": 0.0,
            "same_ensemble_noise_floor_mean": float(same_floor_ch.mean().item()),
            "max_drift_mean": 0.0, "max_drift_std": 0.0,
            "flux_mse_mz_mean": float(flux_floor_ch[0].item()) if flux_floor_ch is not None else None,
            "flux_mse_mz_std": 0.0 if flux_floor_ch is not None else None,
            "flux_mse_e_mean": float(flux_floor_ch[1].item()) if flux_floor_ch is not None else None,
            "flux_mse_e_std": 0.0 if flux_floor_ch is not None else None,
            "flux_mse_mean_mean": float(flux_floor_ch.mean().item()) if flux_floor_ch is not None else None,
            "flux_mse_mean_std": 0.0 if flux_floor_ch is not None else None,
        },
        "persistence": {
            "n_seeds": 0,
            "mse_mz_mean": float(persist_ch[0].item()), "mse_mz_std": 0.0,
            "mse_e_mean": float(persist_ch[1].item()), "mse_e_std": 0.0,
            "mse_mean_mean": float(persist_ch.mean().item()), "mse_mean_std": 0.0,
            "mse_median_mean": float(np.median(persist_traj)), "mse_median_std": 0.0,
            "mse_iqr_mean": float(np.percentile(persist_traj, 75) - np.percentile(persist_traj, 25)),
            "mse_iqr_std": 0.0,
            "same_ensemble_mse_mean": same_persist_mse, "same_ensemble_mse_mean_std": 0.0,
            "denoised_mse_mean": float(persist_ch.mean().item()) - floor_mean,
            "denoised_mse_median": float(np.median(persist_traj)) - floor_mean,
            "traj_mse_mean_ci95": _bootstrap_ci95(persist_traj, np.mean, rng),
            "traj_mse_median_ci95": _bootstrap_ci95(persist_traj, np.median, rng),
            "max_drift_mean": 0.0, "max_drift_std": 0.0,
            "flux_mse_mz_mean": float(zero_flux_ch[0].item()) if zero_flux_ch is not None else None,
            "flux_mse_mz_std": 0.0 if zero_flux_ch is not None else None,
            "flux_mse_e_mean": float(zero_flux_ch[1].item()) if zero_flux_ch is not None else None,
            "flux_mse_e_std": 0.0 if zero_flux_ch is not None else None,
            "flux_mse_mean_mean": float(zero_flux_ch.mean().item()) if zero_flux_ch is not None else None,
            "flux_mse_mean_std": 0.0 if zero_flux_ch is not None else None,
        },
    }

    fick_res = _eval_split_model(
        fick, 1, trajs, deltas, t_start, device,
        gt_fluxes=gt_fluxes, replica_trajs=rep_trajs, replica_fluxes=rep_fluxes,
    )
    summary["linear_fick"] = _aggregate_seeds([fick_res], floor_mean=floor_mean)

    per_traj_by_group: dict[str, np.ndarray] = {}
    per_traj_all: dict[str, np.ndarray] = {
        "persistence": persist_traj,
        "linear_fick": np.asarray(fick_res["per_traj_mse"]),
    }

    if gk_pde is not None:
        gk_res = _eval_split_model(
            gk_pde, 1, trajs, deltas, t_start, device,
            gt_fluxes=gt_fluxes, replica_trajs=rep_trajs, replica_fluxes=rep_fluxes,
        )
        summary["gk_pde"] = _aggregate_seeds([gk_res], floor_mean=floor_mean)
        per_traj_all["gk_pde"] = np.asarray(gk_res["per_traj_mse"])

    for name, payloads in ckpt_groups.items():
        runs = []
        for p in payloads:
            m = _load_model(p, device)
            runs.append(
                _eval_split_model(
                    m, int(p["history_steps"]), trajs, deltas, t_start, device,
                    gt_fluxes=gt_fluxes, replica_trajs=rep_trajs, replica_fluxes=rep_fluxes,
                )
            )
        summary[name] = _aggregate_seeds(runs, floor_mean=floor_mean)
        mean_traj = np.mean([r["per_traj_mse"] for r in runs], axis=0)
        per_traj_by_group[name] = mean_traj
        per_traj_all[name] = mean_traj

    diagnostics = _compute_split_diagnostics(split_blob, per_traj_all)
    return summary, per_traj_by_group, diagnostics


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
    gk_pde: GreenKuboPDEBaseline | None,
    ckpt_groups: dict[str, list[dict]],
    t_start: int,
    device: torch.device,
) -> tuple[dict[str, dict], dict[str, dict[str, np.ndarray]]]:
    """Evaluate all models and baselines on every benchmark in `benchmarks.pt` and extract pulse widths."""
    dx_macro = float(bench_blob["dx_macro"])
    bench_summary: dict[str, dict] = {}
    spreading_curves: dict[str, dict[str, np.ndarray]] = {}
    bench_fluxes = bench_blob.get("fluxes", {})
    bench_rep_fluxes = bench_blob.get("replica_fluxes", {})

    for bname, traj in bench_blob["trajectories"].items():
        delta = float(bench_blob["deltas"][bname])
        u_b = traj.unsqueeze(0).float()               # (1, T, 2, Nx)
        d_b = torch.tensor([delta], dtype=torch.float32)
        reps_b = bench_blob["replica_trajectories"][bname].unsqueeze(0)  # (1, R, T, 2, Nx)
        gt_j_b = bench_fluxes[bname][t_start - 1 :].unsqueeze(0).float() if bname in bench_fluxes else None
        rep_j_b = bench_rep_fluxes[bname].unsqueeze(0) if bname in bench_rep_fluxes else None

        gt = u_b[:, t_start:]
        if reps_b.shape[1] >= 2:
            target_u_other = leave_one_out_replica_targets(reps_b)[:, :, t_start:].float()
            persist_ch = (
                (reps_b[:, :, t_start - 1 : t_start].float().expand_as(target_u_other) - target_u_other) ** 2
            ).mean(dim=(0, 1, 2, 4))
            floor_ch = cross_replica_target_noise_floor(reps_b[:, :, t_start:])
            same_floor_ch = ensemble_noise_floor(reps_b[:, :, t_start:])
        else:
            persist_ch = ((u_b[:, t_start - 1 : t_start].expand_as(gt) - gt) ** 2).mean(dim=(0, 1, 3))
            floor_ch = ensemble_noise_floor(reps_b[:, :, t_start:])
            same_floor_ch = floor_ch

        fick_eval = _eval_split_model(
            fick, 1, u_b, d_b, t_start, device,
            gt_fluxes=gt_j_b, replica_trajs=reps_b, replica_fluxes=rep_j_b,
        )

        entry: dict[str, object] = {
            "delta": delta,
            "noise_floor_mean": float(floor_ch.mean().item()),
            "same_ensemble_noise_floor_mean": float(same_floor_ch.mean().item()),
            "persistence_mean": float(persist_ch.mean().item()),
            "linear_fick_mean": float(fick_eval["mse_mean"]),
            "linear_fick_same_ensemble_mean": float(fick_eval["same_ensemble_mse_mean"]),
            "linear_fick_flux_mse": fick_eval["flux_mse_mean"],
        }

        curves: dict[str, np.ndarray] = {}
        if bname.startswith("linear_"):
            curves["mc_truth"] = _ring_pulse_variance_growth(traj[t_start - 1 :, 0], dx_macro)
            fick_roll = fick.rollout(u_b[:, t_start - 1 : t_start].to(device), d_b.to(device), steps=gt.shape[1])[0, :, 0].cpu()
            curves["linear_fick"] = _ring_pulse_variance_growth(
                torch.cat([traj[t_start - 1 : t_start, 0], fick_roll], dim=0), dx_macro
            )

        if gk_pde is not None:
            gk_eval = _eval_split_model(
                gk_pde, 1, u_b, d_b, t_start, device,
                gt_fluxes=gt_j_b, replica_trajs=reps_b, replica_fluxes=rep_j_b,
            )
            entry["gk_pde_mean"] = float(gk_eval["mse_mean"])
            entry["gk_pde_same_ensemble_mean"] = float(gk_eval["same_ensemble_mse_mean"])
            entry["gk_pde_flux_mse_mean"] = gk_eval["flux_mse_mean"]
            if bname.startswith("linear_"):
                gk_roll = gk_pde.rollout(u_b[:, t_start - 1 : t_start].to(device), d_b.to(device), steps=gt.shape[1])[0, :, 0].cpu()
                curves["gk_pde"] = _ring_pulse_variance_growth(
                    torch.cat([traj[t_start - 1 : t_start, 0], gk_roll], dim=0), dx_macro
                )

        for mname, payloads in ckpt_groups.items():
            runs = []
            m_curves = []
            for p in payloads:
                model = _load_model(p, device)
                m_steps = int(p["history_steps"])
                runs.append(
                    _eval_split_model(
                        model, m_steps, u_b, d_b, t_start, device,
                        gt_fluxes=gt_j_b, replica_trajs=reps_b, replica_fluxes=rep_j_b,
                    )
                )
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
            entry[f"{mname}_same_ensemble_mean"] = agg["same_ensemble_mse_mean_mean"]
            entry[f"{mname}_flux_mse_mean"] = agg["flux_mse_mean_mean"]
            if m_curves:
                curves[mname] = np.mean(m_curves, axis=0)

        bench_summary[bname] = entry
        if curves:
            spreading_curves[bname] = curves

    return bench_summary, spreading_curves


def _format_markdown_table(split_name: str, summary: dict[str, dict]) -> str:
    lines = [
        f"### {split_name}",
        "| Model | Seeds | MSE ($m^z$) | MSE ($e$) | Mean MSE | Median MSE | Flux MSE | Max $|\\Delta\\langle u\\rangle|$ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s in summary.items():
        f_val = s.get("flux_mse_mean_mean")
        if s["n_seeds"] <= 1:
            mz_str = f"{s['mse_mz_mean']:.3e}"
            e_str = f"{s['mse_e_mean']:.3e}"
            m_str = f"{s['mse_mean_mean']:.3e}"
            med_str = f"{s['mse_median_mean']:.3e}"
            f_str = f"{f_val:.3e}" if f_val is not None else "-"
        else:
            mz_str = f"{s['mse_mz_mean']:.3e} ± {s['mse_mz_std']:.1e}"
            e_str = f"{s['mse_e_mean']:.3e} ± {s['mse_e_std']:.1e}"
            m_str = f"{s['mse_mean_mean']:.3e} ± {s['mse_mean_std']:.1e}"
            med_str = f"{s['mse_median_mean']:.3e} ± {s['mse_median_std']:.1e}"
            f_str = f"{f_val:.3e} ± {s['flux_mse_mean_std']:.1e}" if f_val is not None else "-"
        lines.append(
            f"| `{name}` | {s['n_seeds'] or '-'} | {mz_str} | {e_str} | {m_str} | {med_str} | {f_str} | {s['max_drift_mean']:.2e} |"
        )
    return "\n".join(lines)


def _format_benchmark_table(bench_summary: dict[str, dict], model_keys: list[str], has_gk_pde: bool = False) -> str:
    cols = ["noise_floor", "persistence", "linear_fick"] + (["gk_pde"] if has_gk_pde else []) + model_keys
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
    gk_pde: GreenKuboPDEBaseline | None,
    t_start: int,
    device: torch.device,
    smoke_test: bool,
) -> dict:
    lattice_size = int(test_blob["lattice_size"])
    nx_data = int(test_blob["trajectories"].shape[-1])

    states = [
        ("unmagnetized_isotropic", 1.2, 0.0, 1.00),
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
            "beta": beta,
            "field": field,
            "delta": delta,
            "D_gk": gk["D"].tolist(),
            "D_gk_se": gk["D_se"].tolist(),
            "L_gk": (gk["D"] @ gk["chi"]).tolist(),
            "D_gk_two_thirds_tmax": gk["D_two_thirds_tmax"].tolist(),
            "gk_tail_rel_change": float(gk["tail_rel_change"].item()),
        }

        def _summarize_models(models_with_nx: list[tuple[torch.nn.Module, int]]) -> dict[str, object]:
            d_list, l_list, z_list, m_metrics, mod_list = [], [], [], [], []
            for mod, nx_m in models_with_nx:
                disp = linearized_dispersion(mod, gk["u0"], delta, nx=nx_m)
                d_eff = disp["D_eff"]
                l_eff = d_eff.double() @ gk["chi"].double()
                d_list.append(d_eff.numpy())
                l_list.append(l_eff.numpy())
                z_list.append(float(disp["z_eff_lowk"].item()))
                mod_list.append(float(disp["max_companion_modulus"].item()))
                m_metrics.append(onsager_consistency_metrics(d_eff, gk["chi"], gk["D"]))
            d_arr = np.stack(d_list, axis=0)
            l_arr = np.stack(l_list, axis=0)
            z_arr = np.array(z_list, dtype=np.float64)
            recip_arr = np.array([x["reciprocity_rel_err"] for x in m_metrics], dtype=np.float64)
            offdiag_arr = np.array([x["offdiag_reciprocity_err"] for x in m_metrics], dtype=np.float64)
            gk_err_arr = np.array([x["gk_rel_err"] for x in m_metrics], dtype=np.float64)
            eig_arr = np.array([x["min_sym_eig_L"] for x in m_metrics], dtype=np.float64)
            return {
                "D_eff_mean": d_arr.mean(axis=0).tolist(),
                "D_eff_std": _sample_std(d_arr, axis=0).tolist(),
                "L_eff_mean": l_arr.mean(axis=0).tolist(),
                "z_eff_mean": float(np.nanmean(z_arr)),
                "z_eff_std": float(_sample_std(z_arr[~np.isnan(z_arr)])) if np.any(~np.isnan(z_arr)) else 0.0,
                "max_companion_modulus_mean": float(np.mean(mod_list)),
                "reciprocity_rel_err_mean": float(recip_arr.mean()),
                "reciprocity_rel_err_std": float(_sample_std(recip_arr)),
                "offdiag_reciprocity_err_mean": float(offdiag_arr.mean()),
                "offdiag_reciprocity_err_std": float(_sample_std(offdiag_arr)),
                "min_sym_eig_L_mean": float(eig_arr.mean()),
                "gk_rel_err_mean": float(gk_err_arr.mean()),
                "gk_rel_err_std": float(_sample_std(gk_err_arr)),
            }

        if gk_pde is not None:
            entry["gk_pde"] = _summarize_models([(gk_pde, nx_data)])
        for mname in ("flux_M1", "flux_M4", "stencil_M1", "local_M1", "local_M4"):
            if mname not in ckpt_groups:
                continue
            loaded = [(_load_model(p, device), int(p.get("nx_macro", nx_data))) for p in ckpt_groups[mname]]
            entry[mname] = _summarize_models(loaded)
        onsager_report[label] = entry

    # Figure 3: Onsager / Green-Kubo consistency bar comparison across unmagnetized + 3 magnetized states
    fig, axes = plt.subplots(1, len(states), figsize=(16.5, 3.8), sharey=False)
    comp_labels = ["$D_{mm}$", "$D_{me}$", "$D_{em}$", "$D_{ee}$"]
    x = np.arange(4)
    panel_titles = {
        "unmagnetized_isotropic": "Unmagnetized ($\\Delta=1.0, B=0$)",
        "easy_plane": "Easy Plane ($\\Delta=0.75, B=0.4$)",
        "isotropic": "Isotropic ($\\Delta=1.0, B=0.4$)",
        "easy_axis": "Easy Axis ($\\Delta=1.8, B=0.4$)",
    }
    bar_models = [
        ("flux_M1", "Flux FNO (M=1)"),
        ("flux_M4", "Flux FNO (M=4)"),
        ("stencil_M1", "Stencil CNN (M=1)"),
        ("local_M1", "Local MLP (M=1)"),
    ]
    for ax, (label, _, _, delta) in zip(axes, states):
        gk = gk_results[label]
        present = [(k, lbl) for k, lbl in bar_models if k in onsager_report[label]]
        n_bars = 1 + len(present)
        width = min(0.18, 0.78 / n_bars)
        offsets = (np.arange(n_bars) - 0.5 * (n_bars - 1)) * width
        ax.bar(
            x + offsets[0], gk["D"].reshape(-1).numpy(), width=width, yerr=gk["D_se"].reshape(-1).numpy(),
            label="Green-Kubo (eq.)", capsize=2.0,
        )
        for idx_m, (mname, display) in enumerate(present, start=1):
            info = onsager_report[label][mname]
            ax.bar(
                x + offsets[idx_m],
                np.array(info["D_eff_mean"]).reshape(-1),
                width=width,
                yerr=np.array(info["D_eff_std"]).reshape(-1),
                label=display,
                capsize=2.0,
            )
        ax.axhline(0.0, color="k", lw=0.6)
        ax.set_xticks(x, comp_labels)
        ax.set_title(panel_titles.get(label, f"{label} ($\\Delta={delta}$)"))
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Diffusivity matrix entries")
    axes[0].legend(frameon=False, fontsize=7.0)
    fig.tight_layout()
    fig.savefig(fig_dir / "onsager_consistency.png", dpi=160)
    plt.close(fig)

    # Figure 2: 3-panel (1) 3-seed Linearized omega(k), (2) Linear-response pulse spreading, (3) Nonlinear wall
    fig, (ax_disp, ax_lin, ax_wall) = plt.subplots(1, 3, figsize=(15.4, 4.3))
    mag_states = [s for s in states if abs(s[2]) > 1e-12]
    target_group = "flux_M1" if "flux_M1" in ckpt_groups else next(iter(ckpt_groups), None)
    if target_group is not None:
        payloads_tg = ckpt_groups[target_group]
        nx_m0 = int(payloads_tg[0].get("nx_macro", nx_data))
        k_eff_ref = None
        for label, _, _, delta in mag_states:
            re_runs, z_runs = [], []
            for p in payloads_tg:
                model_s = _load_model(p, device)
                nx_s = int(p.get("nx_macro", nx_data))
                disp = linearized_dispersion(model_s, gk_results[label]["u0"], delta, nx=nx_s)
                k_eff_ref = disp["k_eff"].numpy()
                re_runs.append(np.maximum(disp["omega"][:, 0].real.numpy(), 1e-8))
                z_runs.append(float(disp["z_eff_lowk"].item()))
            re_arr = np.stack(re_runs, axis=0)
            re_mean = re_arr.mean(axis=0)
            re_std = _sample_std(re_arr, axis=0)
            z_mean = float(np.nanmean(z_runs))
            line, = ax_disp.loglog(
                k_eff_ref, re_mean, "o-", ms=3.3,
                label=f"$\\Delta={delta}$ ($z_{{\\mathrm{{eff}}}}={z_mean:.2f}$)",
            )
            if len(payloads_tg) > 1:
                ax_disp.fill_between(
                    k_eff_ref,
                    np.maximum(re_mean - re_std, 1e-8),
                    re_mean + re_std,
                    color=line.get_color(),
                    alpha=0.18,
                )
        if k_eff_ref is not None:
            k_ref = np.geomspace(float(k_eff_ref[0]), float(k_eff_ref[min(5, len(k_eff_ref) - 1)]), 20)
            ax_disp.loglog(k_ref, 0.25 * (k_ref ** 2), "k--", lw=1.0, label="$k^2$ (diffusive)")
        ax_disp.set_xlabel("Effective wavenumber $\\tilde{k}$")
        ax_disp.set_ylabel("$\\mathrm{Re}\\,\\omega_{\\mathrm{slow}}(k)$")
        ax_disp.set_title(f"Linearized Dispersion ({target_group}, {len(payloads_tg)}-seed mean)")
        ax_disp.legend(frameon=False, fontsize=7.5)
        ax_disp.grid(alpha=0.25, which="both")

    dt_macro = float(bench_blob["dt_macro"])
    colors = {"linear_easy_plane": "tab:blue", "linear_isotropic": "tab:orange", "linear_easy_axis": "tab:green"}
    for bname, curves in spreading_curves.items():
        c = colors.get(bname, "tab:gray")
        delta_b = bench_blob["deltas"][bname]
        ts = np.arange(len(curves["mc_truth"])) * dt_macro
        ax_lin.plot(ts, curves["mc_truth"], "-", color=c, lw=1.8, label=f"MC $\\Delta={delta_b}$")
        if "local_M1" in curves:
            ax_lin.plot(ts, curves["local_M1"], "-.", color=c, lw=1.1, alpha=0.85)
        if "flux_M1" in curves:
            ax_lin.plot(ts, curves["flux_M1"], "--", color=c, lw=1.2)
        if "flux_M4" in curves:
            ax_lin.plot(ts, curves["flux_M4"], ":", color=c, lw=1.3)
    ax_lin.set_xlabel("Time $t - t_0$")
    ax_lin.set_ylabel("Pulse variance growth $\\Delta\\sigma^2(t)$")
    ax_lin.set_title("Weak Pulses (solid MC, -. local, -- M=1, : M=4)")
    ax_lin.legend(frameon=False, fontsize=7.5)
    ax_lin.grid(alpha=0.25)

    if "nonlinear_domain_wall" in bench_blob["trajectories"]:
        gt_wall = bench_blob["trajectories"]["nonlinear_domain_wall"].float()
        delta_w = float(bench_blob["deltas"]["nonlinear_domain_wall"])
        nx_b = gt_wall.shape[-1]
        xs = np.arange(nx_b) * float(bench_blob["dx_macro"])
        ax_wall.plot(xs, gt_wall[t_start - 1, 0].numpy(), "k:", lw=1.1, label="$m^z(x, t_0)$")
        ax_wall.plot(xs, gt_wall[-1, 0].numpy(), "k-", lw=1.9, label="MC truth $m^z(x, T)$")

        fick_pred = fick.rollout(
            gt_wall[t_start - 1 : t_start].unsqueeze(0).to(device), delta_w, steps=gt_wall.shape[0] - t_start
        )[0, -1, 0].cpu()
        ax_wall.plot(xs, fick_pred.numpy(), "--", color="tab:blue", lw=1.3, label="Linear Fick")

        if gk_pde is not None:
            gk_pred = gk_pde.rollout(
                gt_wall[t_start - 1 : t_start].unsqueeze(0).to(device), delta_w, steps=gt_wall.shape[0] - t_start
            )[0, -1, 0].cpu()
            ax_wall.plot(xs, gk_pred.numpy(), ":", color="tab:purple", lw=1.4, label="GK PDE")

        wall_styles = [
            ("local_M1", "Local MLP (M=1)", "tab:red", "-."),
            ("stencil_M1", "Stencil CNN (M=1)", "tab:cyan", (0, (3, 1, 1, 1))),
            ("flux_M1", "Flux FNO (M=1)", "tab:orange", "-"),
            ("flux_M4", "Flux FNO (M=4)", "tab:green", "--"),
        ]
        for mname, label_str, col, ls in wall_styles:
            if mname not in ckpt_groups:
                continue
            seed_preds = []
            for p in ckpt_groups[mname]:
                m_s = _load_model(p, device)
                m_steps = int(p["history_steps"])
                pred_s = m_s.rollout(
                    gt_wall[t_start - m_steps : t_start].unsqueeze(0).to(device),
                    delta_w,
                    steps=gt_wall.shape[0] - t_start,
                )[0, -1, 0].cpu().numpy()
                seed_preds.append(pred_s)
            ax_wall.plot(xs, np.mean(seed_preds, axis=0), ls=ls, color=col, lw=1.4, label=label_str)

        ax_wall.set_xlabel("Position $x$")
        ax_wall.set_ylabel("$m^z(x, T)$")
        ax_wall.set_title(f"Nonlinear Domain Wall ($\\Delta={delta_w}$, seed mean)")
        ax_wall.legend(frameon=False, fontsize=7.2)
        ax_wall.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(fig_dir / "dispersion_and_benchmarks.png", dpi=160)
    plt.close(fig)

    return onsager_report


@torch.no_grad()
def _run_stability_and_learning_diagnostics(
    ckpt_groups: dict[str, list[dict]],
    fick: LinearFickBaseline,
    gk_pde: GreenKuboPDEBaseline | None,
    test_blob: dict,
    t_start: int,
    horizon: int,
    fig_dir: Path,
    device: torch.device,
    smoke_test: bool,
) -> dict[str, dict]:
    """
    Evaluate overfitting learning curves (from checkpoint `train_history`), 3x extended-horizon
    rollout stability on `test.pt`, and a state-space passivity grid scan across (beta, B, delta).
    """
    nx_data = int(test_blob["trajectories"].shape[-1])
    dt_macro = float(test_blob["dt_macro"])
    trajs = test_blob["trajectories"].float()
    deltas = test_blob["deltas"].float()

    fig, (ax_short, ax_full, ax_long) = plt.subplots(1, 3, figsize=(15.6, 4.2))
    palette = {
        "flux_M1": "tab:orange",
        "flux_M4": "tab:green",
        "stencil_M1": "tab:cyan",
        "local_M1": "tab:red",
        "local_M4": "tab:pink",
        "projected_M1": "tab:purple",
        "unconstrained_M1": "tab:brown",
    }

    training_diag: dict[str, dict] = {}
    for mname, payloads in ckpt_groups.items():
        histories = [p.get("train_history", []) for p in payloads if p.get("train_history")]
        if not histories:
            continue
        min_len = min(len(h) for h in histories)
        if min_len == 0:
            continue
        epochs = np.array([h["epoch"] for h in histories[0][:min_len]], dtype=np.float64)
        tr_mse = np.array([[row["train_mse"] for row in h[:min_len]] for h in histories], dtype=np.float64)
        va_mse = np.array([[row["val_mse"] for row in h[:min_len]] for h in histories], dtype=np.float64)
        fl_mse = np.array([[row["full_mse"] for row in h[:min_len]] for h in histories], dtype=np.float64)

        best_epochs = [int(p.get("best_epoch", min_len)) for p in payloads]
        ratios_8step, ratios_late = [], []
        for s_idx, h in enumerate(histories):
            b_idx = min(max(best_epochs[s_idx] - 1, 0), len(h) - 1)
            ratios_8step.append(h[b_idx]["train_mse"] / max(h[b_idx]["val_mse"], 1e-15))
            ratios_late.append(h[-1]["full_mse"] / max(h[b_idx]["full_mse"], 1e-15))

        training_diag[mname] = {
            "epochs_logged": int(min_len),
            "best_epoch_mean": float(np.mean(best_epochs)),
            "best_epoch_min": int(min(best_epochs)),
            "best_epoch_max": int(max(best_epochs)),
            "train_to_val_8step_ratio_mean": float(np.mean(ratios_8step)),
            "final_to_best_full_val_ratio_mean": float(np.mean(ratios_late)),
        }

        if mname in ("flux_M1", "flux_M4", "stencil_M1", "local_M1", "local_M4", "projected_M1"):
            col = palette.get(mname, "tab:gray")
            ax_short.semilogy(epochs, tr_mse.mean(axis=0), "--", color=col, lw=1.1, alpha=0.8)
            ax_short.semilogy(epochs, va_mse.mean(axis=0), "-", color=col, lw=1.5, label=mname)

            fl_mean = fl_mse.mean(axis=0)
            fl_std = _sample_std(fl_mse, axis=0)
            ax_full.semilogy(epochs, fl_mean, "-", color=col, lw=1.5, label=mname)
            if len(histories) > 1:
                ax_full.fill_between(
                    epochs, np.maximum(fl_mean - fl_std, 1e-8), fl_mean + fl_std, color=col, alpha=0.15
                )

    ax_short.set_xlabel("Epoch")
    ax_short.set_ylabel("8-step Rollout MSE")
    ax_short.set_title("8-Step Curves (-- train, - val)")
    if training_diag:
        ax_short.legend(frameon=False, fontsize=7.5)
    ax_short.grid(alpha=0.25, which="both")

    ax_full.set_xlabel("Epoch")
    ax_full.set_ylabel("Full-Horizon Validation MSE")
    ax_full.set_title("Full-Horizon Validation Curve (mean ± std)")
    if training_diag:
        ax_full.legend(frameon=False, fontsize=7.5)
    ax_full.grid(alpha=0.25, which="both")

    # Panel 3: 3x extended-horizon rollout stability on test.pt
    long_steps = 3 * horizon
    u_dev = trajs.to(device)
    d_dev = deltas.to(device)

    def _spatial_var_curve(seq: torch.Tensor) -> np.ndarray:
        centered = seq - seq.mean(dim=-1, keepdim=True)
        return (centered ** 2).mean(dim=(0, 2, 3)).cpu().numpy()

    gt_seq = trajs[:, t_start - 1 :]
    ts_gt = (np.arange(gt_seq.shape[1]) + (t_start - 1)) * dt_macro
    ax_long.semilogy(ts_gt, _spatial_var_curve(gt_seq), "k-", lw=2.0, label="MC truth ($t \\leq T$)")

    ts_long = (np.arange(long_steps + 1) + (t_start - 1)) * dt_macro
    extended_report: dict[str, dict] = {}

    fick_long = fick.rollout(u_dev[:, t_start - 1 : t_start], d_dev, steps=long_steps).cpu()
    fick_full = torch.cat([trajs[:, t_start - 1 : t_start], fick_long], dim=1)
    fick_sv = _spatial_var_curve(fick_full)
    extended_report["linear_fick"] = {
        "steps": int(long_steps),
        "all_finite": bool(torch.isfinite(fick_long).all().item()),
        "max_drift_mean": float(conservation_drift(fick_long, trajs[:, t_start - 1]).item()),
        "final_to_initial_spatial_var_ratio": float(fick_sv[-1] / max(fick_sv[0], 1e-15)),
    }
    ax_long.semilogy(ts_long, np.maximum(fick_sv, 1e-8), "--", color="tab:blue", lw=1.2, label="linear_fick")

    if gk_pde is not None:
        gk_long = gk_pde.rollout(u_dev[:, t_start - 1 : t_start], d_dev, steps=long_steps).cpu()
        gk_full = torch.cat([trajs[:, t_start - 1 : t_start], gk_long], dim=1)
        gk_sv = _spatial_var_curve(gk_full)
        extended_report["gk_pde"] = {
            "steps": int(long_steps),
            "all_finite": bool(torch.isfinite(gk_long).all().item()),
            "max_drift_mean": float(conservation_drift(gk_long, trajs[:, t_start - 1]).item()),
            "final_to_initial_spatial_var_ratio": float(gk_sv[-1] / max(gk_sv[0], 1e-15)),
        }
        ax_long.semilogy(ts_long, np.maximum(gk_sv, 1e-8), ":", color="tab:olive", lw=1.3, label="gk_pde")

    for mname, payloads in ckpt_groups.items():
        sv_curves, drifts, ratios = [], [], []
        all_fin = True
        for p in payloads:
            m_s = _load_model(p, device)
            m_steps = int(p["history_steps"])
            pred_long = m_s.rollout(u_dev[:, t_start - m_steps : t_start], d_dev, steps=long_steps).cpu()
            fin = bool(torch.isfinite(pred_long).all().item())
            all_fin = all_fin and fin
            if fin:
                full_seq = torch.cat([trajs[:, t_start - 1 : t_start], pred_long], dim=1)
                sv = _spatial_var_curve(full_seq)
                sv_curves.append(sv)
                drifts.append(float(conservation_drift(pred_long, trajs[:, t_start - 1]).item()))
                ratios.append(float(sv[-1] / max(sv[0], 1e-15)))
        extended_report[mname] = {
            "steps": int(long_steps),
            "all_finite": all_fin,
            "max_drift_mean": float(np.mean(drifts)) if drifts else float("nan"),
            "final_to_initial_spatial_var_ratio": float(np.mean(ratios)) if ratios else float("nan"),
        }
        if sv_curves and mname in ("flux_M1", "flux_M4", "stencil_M1", "local_M1", "local_M4", "projected_M1"):
            ax_long.semilogy(
                ts_long,
                np.maximum(np.mean(sv_curves, axis=0), 1e-8),
                "-",
                color=palette.get(mname, "tab:gray"),
                lw=1.4,
                label=mname,
            )

    ax_long.axvline(ts_gt[-1], color="gray", ls=":", lw=1.0, label="Dataset horizon $T$")
    ax_long.set_xlabel("Physical time $t$")
    ax_long.set_ylabel("Mean spatial variance $\\langle (u - \\bar{u})^2 \\rangle$")
    ax_long.set_title("3× Horizon Relaxation & Stability")
    ax_long.legend(frameon=False, fontsize=7.0)
    ax_long.grid(alpha=0.25, which="both")

    fig.tight_layout()
    fig.savefig(fig_dir / "training_and_stability.png", dpi=160)
    plt.close(fig)

    # State-space passivity & symmetry grid scan
    scan_grid = (
        dict(betas=(0.8, 1.5), fields=(0.0, 0.4), deltas=(0.8, 1.8))
        if smoke_test
        else dict(betas=(0.7, 1.2, 1.8), fields=(0.0, 0.4, 1.0), deltas=(0.75, 1.2, 2.0))
    )
    passivity_report: dict[str, dict] = {}

    def _agg_passivity(scans: list[dict[str, float | int]]) -> dict[str, float | int]:
        return {
            "n_states_per_seed": int(scans[0]["n_states"]),
            "mode_stable_fraction_mean": float(np.mean([s["n_mode_stable"] / s["n_states"] for s in scans])),
            "entropy_positive_fraction_mean": float(np.mean([s["n_entropy_positive"] / s["n_states"] for s in scans])),
            "passive_fraction_mean": float(np.mean([s["n_passive"] / s["n_states"] for s in scans])),
            "worst_min_re_omega": float(min(s["min_re_omega"] for s in scans)),
            "worst_max_companion_modulus": float(max(s["max_companion_modulus"] for s in scans)),
            "worst_min_sym_eig_L": float(min(s["min_sym_eig_L"] for s in scans)),
            "worst_reciprocity_rel_err": float(max(s["max_reciprocity_rel_err"] for s in scans)),
            "worst_magnetized_offdiag_reciprocity_err": float(
                max(s["max_magnetized_offdiag_reciprocity_err"] for s in scans)
            ),
            "worst_unmagnetized_cross_ratio": float(max(s["max_unmagnetized_cross_ratio"] for s in scans)),
        }

    if gk_pde is not None:
        passivity_report["gk_pde"] = _agg_passivity([scan_state_space_passivity(gk_pde, nx=nx_data, **scan_grid)])

    for mname in ("flux_M1", "flux_M4", "stencil_M1", "local_M1", "local_M4"):
        if mname not in ckpt_groups:
            continue
        scans = []
        for p in ckpt_groups[mname]:
            m_s = _load_model(p, device)
            nx_s = int(p.get("nx_macro", nx_data))
            scans.append(scan_state_space_passivity(m_s, nx=nx_s, **scan_grid))
        passivity_report[mname] = _agg_passivity(scans)

    return {
        "training_curves": training_diag,
        "extended_rollout_3x": extended_report,
        "passivity_scan": passivity_report,
    }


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
    gk_pde: GreenKuboPDEBaseline | None,
    ckpt_groups: dict[str, list[dict]],
    id_summary: dict[str, dict],
    horizon: int,
    device: torch.device,
    smoke_test: bool,
) -> dict[str, float | int]:
    length = int(test_blob["lattice_size"])
    nx = length // int(test_blob["block_size"])
    num_chains = 256 if smoke_test else int(test_blob["num_chains"])
    num_replicas = int(test_blob.get("num_replicas", 2))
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

    # Equal-accuracy MC ensemble size matched to best neural model's denoised cross-replica MSE
    floor_mean = float(id_summary["noise_floor"]["mse_mean_mean"])
    neural_mses = [
        float(id_summary[m]["mse_mean_mean"])
        for m in ckpt_groups
        if m in id_summary and isinstance(id_summary[m].get("mse_mean_mean"), (int, float))
    ]
    best_mse = min(neural_mses) if neural_mses else (2.0 * floor_mean)
    n_rep_chains = max(1, num_chains // max(1, num_replicas))
    excess_mse = max(best_mse - floor_mean, 0.1 * max(floor_mean, 1e-12))
    n_eq = max(2, 2 * round(0.5 * n_rep_chains * max(floor_mean, 1e-12) / excess_mse))
    n_eq = min(n_eq, num_chains)

    raw_eq = torch.randn((n_eq, length, 3), device=device)
    spins_eq = raw_eq / torch.linalg.norm(raw_eq, dim=-1, keepdim=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    evolve(spins_eq, delta=1.4, dt=0.05, steps_per_snapshot=steps_per_snap, num_snapshots=horizon)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_eq_evolve = time.perf_counter() - t0

    beta_prof = test_blob["beta_profiles"][0]
    field_prof = test_blob["field_profiles"][0]
    delta0 = float(test_blob["deltas"][0])
    exact0 = local_gibbs_expectations(beta_prof, field_prof, delta0)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    eq_spins, _ = sample_equilibrated_local_gibbs(
        num_chains=n_eq,
        beta_profile=beta_prof.to(device),
        field_profile=field_prof.to(device),
        delta=delta0,
        min_sweeps=200 if smoke_test else 400,
        max_sweeps=800 if smoke_test else 4000,
        check_every=200 if smoke_test else 400,
        exact=exact0,
    )
    evolve(eq_spins, delta=delta0, dt=0.05, steps_per_snapshot=steps_per_snap, num_snapshots=horizon)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_eq_with_equil = time.perf_counter() - t0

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

    out: dict[str, float | int] = {
        "microscopic_mc_sec": t_micro,
        "equal_accuracy_mc_chains": int(n_eq),
        "equal_accuracy_mc_evolve_sec": t_eq_evolve,
        "equal_accuracy_mc_with_equil_sec": t_eq_with_equil,
        "fvm_pde_sec": t_pde,
    }
    if gk_pde is not None:
        gk_d = gk_pde.to(device)
        gk_d.rollout(u_init, 1.4, steps=2)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            gk_d.rollout(u_init, 1.4, steps=horizon)
        if device.type == "cuda":
            torch.cuda.synchronize()
        out["gk_pde_sec"] = (time.perf_counter() - t0) / 10.0

    for mname in ("local_M1", "local_M4", "stencil_M1", "flux_M1", "flux_M4"):
        if mname not in ckpt_groups:
            continue
        p = ckpt_groups[mname][0]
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
        out[f"{mname}_sec"] = (time.perf_counter() - t0) / 10.0
    return out


def _build_or_load_gk_pde(
    test_blob: dict,
    train_blob: dict,
    cache_path: Path,
    recompute: bool,
    device: torch.device,
    smoke_test: bool,
) -> GreenKuboPDEBaseline:
    lattice_size = int(test_blob["lattice_size"])
    if cache_path.exists() and not recompute:
        gk_table = torch.load(cache_path, map_location="cpu", weights_only=True)
        print(f"Loaded cached Green-Kubo lookup table from {cache_path}")
    else:
        if smoke_test:
            deltas = (0.5, 1.5, 2.5)
            betas = (0.4, 1.6)
            fields = (0.0, 1.0)
            gk_cfg = dict(length=lattice_size, num_chains=256, num_replicas=4, dt=0.05, t_max=2.5, run_factor=2)
        else:
            deltas = (0.50, 0.75, 1.00, 1.40, 1.80, 2.20, 2.50)
            betas = (0.25, 0.70, 1.20, 1.75, 2.35)
            fields = (0.0, 0.04, 0.35, 1.00, 1.80)
            gk_cfg = dict(length=lattice_size, num_chains=2048, num_replicas=4, dt=0.05, t_max=15.0, run_factor=3)
        print(
            f"Building Green-Kubo lookup table ({len(deltas)}x{len(betas)}x{len(fields)} = "
            f"{len(deltas) * len(betas) * len(fields)} states) on {device}..."
        )
        gk_table = GreenKuboPDEBaseline.build_lookup_table(
            deltas=deltas, betas=betas, fields=fields, gk_cfg=gk_cfg, device=device
        )
        torch.save(gk_table, cache_path)
        print(f"Saved Green-Kubo lookup table to {cache_path}")

    return GreenKuboPDEBaseline(
        gk_table,
        dt_macro=float(train_blob["dt_macro"]),
        dx_macro=float(train_blob["dx_macro"]),
        substeps=8,
    ).to(device).eval()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate XXZ neural hydrodynamics models and baselines.")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--fig-dir", type=str, default="figures")
    parser.add_argument("--recompute-gk-table", action="store_true", help="Rebuild cached Green-Kubo lookup table.")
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

    gk_cache = (fig_dir / "gk_lookup_table.pt") if args.smoke_test else (ckpt_dir / "gk_lookup_table.pt")
    gk_pde = _build_or_load_gk_pde(
        test_blob, train_blob, gk_cache, recompute=args.recompute_gk_table, device=device, smoke_test=args.smoke_test
    )

    id_summary, id_traj_err, id_diag = _split_baselines_and_models(test_blob, fick, gk_pde, ckpt_groups, t_start, device)
    ood_summary, ood_traj_err, ood_diag = _split_baselines_and_models(ood_blob, fick, gk_pde, ckpt_groups, t_start, device)
    bench_summary, spreading_curves = _evaluate_benchmarks(bench_blob, fick, gk_pde, ckpt_groups, t_start, device)

    print(_format_markdown_table(f"In-Distribution Test (delta in [0.6, 2.2], horizon={horizon})", id_summary))
    print()
    print(_format_markdown_table(f"Out-of-Distribution Test (delta in [0.5, 0.6) U (2.2, 2.5], horizon={horizon})", ood_summary))
    print()
    print(_format_benchmark_table(bench_summary, list(ckpt_groups.keys()), has_gk_pde=True))

    _plot_closure_map(
        test_blob, ood_blob, id_traj_err, ood_traj_err,
        id_summary["noise_floor"]["mse_mean_mean"], fig_dir,
    )
    onsager_report = _run_onsager_and_dispersion(
        ckpt_groups, fig_dir, test_blob, bench_blob, spreading_curves,
        fick, gk_pde, t_start, device, smoke_test=args.smoke_test,
    )
    stability_report = _run_stability_and_learning_diagnostics(
        ckpt_groups, fick, gk_pde, test_blob, t_start, horizon, fig_dir, device, smoke_test=args.smoke_test,
    )
    runtimes = _benchmark_runtimes(
        test_blob, fick, gk_pde, ckpt_groups, id_summary, horizon, device, smoke_test=args.smoke_test
    )

    print("\n### Single-Trajectory Wall-Clock Runtime")
    for k, v in runtimes.items():
        if k.endswith("_chains"):
            print(f"  {k:34s}: {int(v)}")
        else:
            print(f"  {k:34s}: {v * 1e3:8.2f} ms")

    out_json = (fig_dir / "evaluation_summary.json") if args.smoke_test else (ckpt_dir / "evaluation_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "smoke_test": bool(args.smoke_test),
                "device": str(device),
                "horizon_steps": horizon,
                "scoring_mode": "cross_replica_leave_one_out",
                "in_distribution_test": id_summary,
                "in_distribution_diagnostics": id_diag,
                "ood_test": ood_summary,
                "ood_diagnostics": ood_diag,
                "benchmarks": bench_summary,
                "onsager_consistency": onsager_report,
                "stability_and_generalization": stability_report,
                "runtimes_sec": runtimes,
            },
            f,
            indent=2,
        )
    print(f"\nSaved figures to {fig_dir} and summary JSON to {out_json}")


if __name__ == "__main__":
    main()
