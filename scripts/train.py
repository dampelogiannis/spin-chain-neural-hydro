"""
Train neural operators and local constitutive baselines on XXZ trajectories.

Usage:
    python scripts/train.py --smoke-test
    python scripts/train.py --model flux --history-steps 1 --seed 0
    python scripts/train.py --model flux --history-steps 4 --seed 0
    python scripts/train.py --model local --history-steps 1 --seed 0
    python scripts/train.py --model projected --history-steps 1 --seed 0
    python scripts/train.py --model unconstrained --history-steps 1 --seed 0
"""

from __future__ import annotations
import argparse
import copy
import math
from pathlib import Path
import sys
import time
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import HydroTrajectoryDataset
from src.losses import SobolevRolloutLoss, conservation_drift, ensemble_noise_floor, persistence_mse
from src.models import build_model

ROLLOUT_STEPS = 8
MODES = 12
WIDTH = 32
STENCIL_WIDTH = 64
STENCIL_LAYERS = 4
STENCIL_KERNEL = 3
LOCAL_WIDTH = 64
NUM_LAYERS = 4
LOCAL_LAYERS = 3
LOCAL_SUBSTEPS = 4
VAL_ROLLOUT_T_START = 4
GRAD_WEIGHT = 0.2
FLUX_WEIGHT = 1e-3
BATCH_SIZE = 64
LR = 2e-3
WEIGHT_DECAY = 1e-3


@torch.no_grad()
def reference_levels(val_blob: dict, val_loader: DataLoader) -> dict[str, list[float]]:
    """Validation Monte Carlo sampling variance (from replicas) and persistence MSE per channel."""
    out: dict[str, list[float]] = {}
    if "replica_trajectories" in val_blob:
        out["noise_floor"] = ensemble_noise_floor(val_blob["replica_trajectories"]).tolist()
    sq_sum, n = torch.zeros(2), 0
    for batch in val_loader:
        history, targets = batch[0], batch[1]
        sq_sum += persistence_mse(history, targets) * history.shape[0]
        n += history.shape[0]
    out["persistence"] = (sq_sum / max(1, n)).tolist()
    return out


def augment_xxz_symmetries(
    history: torch.Tensor,
    targets: torch.Tensor,
    flux_targets: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """
    Exact discrete XXZ symmetries preserving coarse finite-volume continuity:
      1. Spatial parity P: u[I] -> u[Nx-1-I], staggered face current j[I+1/2] -> -j[Nx-2-I + 1/2].
      2. SO(3) pi-rotation R_x(pi): [m^z, e] -> [-m^z, +e] and [j^z, j^E] -> [-j^z, +j^E].
    """
    bsz = history.shape[0]
    device = history.device

    r1 = torch.rand((bsz, 1, 1, 1), device=device, generator=generator)
    r2 = torch.rand((bsz, 1, 1, 1), device=device, generator=generator)
    flip_space = r1 < 0.5

    history = torch.where(flip_space, torch.flip(history, dims=[-1]), history)
    targets = torch.where(flip_space, torch.flip(targets, dims=[-1]), targets)
    if flux_targets is not None:
        flipped_j = -torch.roll(torch.flip(flux_targets, dims=[-1]), shifts=-1, dims=-1)
        flux_targets = torch.where(flip_space, flipped_j, flux_targets)

    mz_sign = torch.where(r2 < 0.5, -1.0, 1.0).to(dtype=history.dtype)
    channel_sign = torch.cat([mz_sign, torch.ones_like(mz_sign)], dim=2)
    history = history * channel_sign
    targets = targets * channel_sign
    if flux_targets is not None:
        flux_targets = flux_targets * channel_sign

    return history, targets, flux_targets


def _unpack_batch(
    batch: tuple[torch.Tensor, ...], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    if len(batch) == 4:
        history, targets, flux_targets, delta = batch
        return history.to(device), targets.to(device), flux_targets.to(device), delta.to(device)
    history, targets, delta = batch
    return history.to(device), targets.to(device), None, delta.to(device)


@torch.no_grad()
def evaluate_rollout(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: SobolevRolloutLoss,
    rollout_steps: int,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    sums = {"loss": 0.0, "mse": 0.0, "mse_mz": 0.0, "mse_e": 0.0, "grad_mse": 0.0, "flux_mse": 0.0}
    max_drift = 0.0
    n_samples = 0

    for batch in loader:
        history, targets, flux_targets, delta = _unpack_batch(batch, device)
        preds, pred_flux = model.rollout(history, delta, steps=rollout_steps, return_fluxes=True)
        _, metrics = criterion(preds, targets, pred_flux, flux_targets)
        drift = conservation_drift(preds, history[:, -1]).item()

        bsz = history.shape[0]
        for k in sums:
            sums[k] += metrics[k] * bsz
        max_drift = max(max_drift, drift)
        n_samples += bsz

    out = {k: v / max(1, n_samples) for k, v in sums.items()}
    out["max_drift"] = max_drift
    return out


@torch.no_grad()
def evaluate_full_horizon(
    model: torch.nn.Module,
    trajectories: torch.Tensor,
    deltas: torch.Tensor,
    history_steps: int,
    channel_scale: torch.Tensor,
    device: torch.device,
    t_start: int = VAL_ROLLOUT_T_START,
) -> dict[str, float]:
    """
    Evaluate full-horizon validation rollout starting from a common index `max(t_start, history_steps)`
    so M=1 and M=4 models are judged on the exact same validation window, using a flux-free
    channel-normalized state MSE identical across all model families.
    """
    model.eval()
    trajs = trajectories.to(device).float()
    deltas_d = deltas.to(device).float()
    scale_d = torch.clamp(channel_scale.to(device).float().view(2), min=1e-6)

    start = min(max(int(t_start), int(history_steps)), trajs.shape[1] - 1)
    init_history = trajs[:, start - history_steps : start]
    gt_future = trajs[:, start:]
    pred_future = model.rollout(init_history, deltas_d, steps=gt_future.shape[1])
    per_ch = ((pred_future - gt_future) ** 2).mean(dim=(0, 1, 3))
    norm_mse = (per_ch / (scale_d ** 2)).mean()
    return {
        "full_norm_mse": float(norm_mse.item()),
        "full_mse": float(per_ch.mean().item()),
        "full_mse_mz": float(per_ch[0].item()),
        "full_mse_e": float(per_ch[1].item()),
        "full_drift": conservation_drift(pred_future, init_history[:, -1]).item(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train models on XXZ hydrodynamic trajectories.")
    parser.add_argument(
        "--model",
        type=str,
        default="flux",
        choices=["flux", "stencil", "local", "projected", "unconstrained"],
    )
    parser.add_argument("--history-steps", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--smoke-test", action="store_true", help="5-epoch CPU sanity check.")
    args = parser.parse_args()

    epochs = 5 if args.smoke_test else args.epochs
    batch_size = 16 if args.smoke_test else BATCH_SIZE
    rollout_steps = 6 if args.smoke_test else ROLLOUT_STEPS

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = PROJECT_ROOT / args.data_dir
    train_blob = torch.load(data_dir / "train.pt", map_location="cpu", weights_only=True)
    val_blob = torch.load(data_dir / "val.pt", map_location="cpu", weights_only=True)

    dt_macro = float(train_blob["dt_macro"])
    dx_macro = float(train_blob["dx_macro"])
    nx_macro = int(train_blob["trajectories"].shape[-1])
    train_fluxes = train_blob.get("fluxes")
    val_fluxes = val_blob.get("fluxes")

    train_ds = HydroTrajectoryDataset(
        trajectories=train_blob["trajectories"],
        deltas=train_blob["deltas"],
        history_steps=args.history_steps,
        rollout_steps=rollout_steps,
        fluxes=train_fluxes,
    )
    val_ds = HydroTrajectoryDataset(
        trajectories=val_blob["trajectories"],
        deltas=val_blob["deltas"],
        history_steps=args.history_steps,
        rollout_steps=rollout_steps,
        fluxes=val_fluxes,
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    if args.model == "local":
        model_config = {
            "history_steps": args.history_steps,
            "width": LOCAL_WIDTH,
            "num_layers": LOCAL_LAYERS,
            "dt_macro": dt_macro,
            "dx_macro": dx_macro,
            "substeps": LOCAL_SUBSTEPS,
        }
    elif args.model == "stencil":
        model_config = {
            "history_steps": args.history_steps,
            "width": STENCIL_WIDTH,
            "num_layers": STENCIL_LAYERS,
            "kernel_size": STENCIL_KERNEL,
            "dt_macro": dt_macro,
            "dx_macro": dx_macro,
        }
    else:
        model_config = {
            "history_steps": args.history_steps,
            "modes": MODES,
            "width": WIDTH,
            "num_layers": NUM_LAYERS,
            "dt_macro": dt_macro,
            "dx_macro": dx_macro,
        }
    model = build_model(args.model, **model_config).to(device)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    channel_scale = train_blob["trajectories"].float().std(dim=(0, 1, 3))
    flux_scale = train_fluxes.float().std(dim=(0, 1, 3)) if train_fluxes is not None else None
    use_flux = bool(getattr(model, "supports_flux_supervision", False) and train_fluxes is not None)

    criterion = SobolevRolloutLoss(
        dx=dx_macro,
        grad_weight=GRAD_WEIGHT,
        flux_weight=FLUX_WEIGHT if use_flux else 0.0,
        channel_scale=channel_scale,
        flux_scale=flux_scale,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    ckpt_dir = PROJECT_ROOT / args.ckpt_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{args.model}_M{args.history_steps}_s{args.seed}_best.pt"

    print(
        f"Training {args.model.upper()} (M={args.history_steps}, K={rollout_steps}, seed={args.seed}) "
        f"on {device} | params={num_params:,} | windows={len(train_ds):,} | flux_loss={use_flux}"
    )
    refs = reference_levels(val_blob, val_loader)
    for name, per_channel in refs.items():
        print(
            f"  reference {name:12s} MSE: m^z={per_channel[0]:.3e}  e={per_channel[1]:.3e}  "
            f"mean={sum(per_channel) / 2:.3e}"
        )

    best_val_score = float("inf")
    best_val_loss = float("inf")
    best_epoch = 0
    best_full_mse = float("inf")
    best_payload: dict | None = None
    history_log: list[dict[str, float]] = []
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = train_mse_sum = train_mz_sum = train_e_sum = 0.0
        n_train = 0

        for batch in train_loader:
            history, targets, flux_targets, delta = _unpack_batch(batch, device)
            history, targets, flux_targets = augment_xxz_symmetries(history, targets, flux_targets)

            optimizer.zero_grad(set_to_none=True)
            preds, pred_flux = model.rollout(history, delta, steps=rollout_steps, return_fluxes=True)
            loss, metrics = criterion(preds, targets, pred_flux, flux_targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            bsz = history.shape[0]
            train_loss_sum += metrics["loss"] * bsz
            train_mse_sum += metrics["mse"] * bsz
            train_mz_sum += metrics["mse_mz"] * bsz
            train_e_sum += metrics["mse_e"] * bsz
            n_train += bsz

        scheduler.step()

        denom = max(1, n_train)
        train_loss = train_loss_sum / denom
        train_mse = train_mse_sum / denom
        val_metrics = evaluate_rollout(model, val_loader, criterion, rollout_steps, device)
        full_info = evaluate_full_horizon(
            model, val_blob["trajectories"], val_blob["deltas"], args.history_steps, channel_scale, device
        )

        history_log.append({
            "epoch": float(epoch),
            "train_loss": train_loss,
            "train_mse": train_mse,
            "train_mse_mz": train_mz_sum / denom,
            "train_mse_e": train_e_sum / denom,
            "val_loss": val_metrics["loss"],
            "val_mse": val_metrics["mse"],
            "val_mse_mz": val_metrics["mse_mz"],
            "val_mse_e": val_metrics["mse_e"],
            "val_flux_mse": val_metrics["flux_mse"],
            **full_info,
        })

        val_score = full_info["full_norm_mse"]
        if (
            math.isfinite(val_metrics["loss"])
            and math.isfinite(val_score)
            and val_score < best_val_score
        ):
            best_val_score = val_score
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            best_full_mse = full_info["full_mse"]
            best_payload = {
                "model_type": args.model,
                "model_config": model_config,
                "model_state_dict": copy.deepcopy(model.state_dict()),
                "history_steps": args.history_steps,
                "rollout_steps": rollout_steps,
                "seed": args.seed,
                "dt_macro": dt_macro,
                "dx_macro": dx_macro,
                "nx_macro": nx_macro,
                "channel_scale": channel_scale,
                "flux_scale": flux_scale,
                "selection_metric": "full_norm_mse",
                "best_epoch": best_epoch,
                "best_val_score": best_val_score,
                "best_val_loss": best_val_loss,
                "best_full_rollout_mse": best_full_mse,
                "train_history": list(history_log),
                "reference_levels": refs,
            }
            torch.save(best_payload, ckpt_path)

        log_every = 1 if args.smoke_test else max(1, epochs // 10)
        if epoch == 1 or epoch % log_every == 0 or epoch == epochs:
            lr_now = scheduler.get_last_lr()[0]
            print(
                f"[Epoch {epoch:3d}/{epochs}] "
                f"val_loss={val_metrics['loss']:.3e} | "
                f"val_MSE=[{val_metrics['mse_mz']:.2e}, {val_metrics['mse_e']:.2e}] | "
                f"full_MSE={full_info['full_mse']:.3e} | max|d<u>|={full_info['full_drift']:.1e} | "
                f"lr={lr_now:.1e} | {time.time() - t0:.1f}s"
            )

    if best_payload is not None:
        best_payload["train_history"] = history_log
        torch.save(best_payload, ckpt_path)

    print(
        f"\nBest checkpoint saved to {ckpt_path} "
        f"(epoch {best_epoch}, full_norm_MSE={best_val_score:.4e}, full_MSE={best_full_mse:.4e})"
    )


if __name__ == "__main__":
    main()
