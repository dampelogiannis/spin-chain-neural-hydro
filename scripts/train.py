"""
This is the cool thing. train Flux-Form or Unconstrained 1D FNOs on coarse-grained XXZ spin-chain hydrodynamics.

Examples:
    # Fast local CPU check::
    python scripts/train.py --smoke-test

    # Full training & ablations :
    python scripts/train.py --model flux --history-steps 1
    python scripts/train.py --model flux --history-steps 4
    python scripts/train.py --model unconstrained --history-steps 1
"""

from __future__ import annotations
import argparse
from pathlib import Path
import sys
import time
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import HydroTrajectoryDataset
from src.losses import SobolevRolloutLoss, conservation_drift
from src.models import build_model


def _augment_xxz_symmetries(
    history: torch.Tensor,
    targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Appply exact discrete symmetries of the coarse-grained XXZ Hamiltonian:
      1. spatial parity P: x -> -x (reverses ring orientation for both m^z and e).
      2. canonical pi-rotation R_x(pi) = diag(1, -1, -1) in SO(3): commutes with
         diag(1, 1, delta) and preserves bond energies h_i, mapping [m^z, e] -> [-m^z, +e].
    """
    bsz = history.shape[0]
    device = history.device

    flip_space = torch.rand((bsz, 1, 1, 1), device=device) < 0.5
    history = torch.where(flip_space, torch.flip(history, dims=[-1]), history)
    targets = torch.where(flip_space, torch.flip(targets, dims=[-1]), targets)

    mz_sign = torch.where(
        torch.rand((bsz, 1, 1, 1), device=device) < 0.5, -1.0, 1.0
    ).to(dtype=history.dtype)
    channel_sign = torch.cat([mz_sign, torch.ones_like(mz_sign)], dim=2)  # (B, 1, 2, 1)
    return history * channel_sign, targets * channel_sign


@torch.no_grad()
def evaluate_rollout(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: SobolevRolloutLoss,
    rollout_steps: int,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_mse = 0.0
    total_grad = 0.0
    max_drift = 0.0
    n_samples = 0

    for history, targets, delta in loader:
        history = history.to(device)
        targets = targets.to(device)
        delta = delta.to(device)

        preds = model.rollout(history, delta, steps=rollout_steps)
        _, metrics = criterion(preds, targets)
        drift = conservation_drift(preds, history[:, -1]).item()

        bsz = history.shape[0]
        total_loss += metrics["loss"] * bsz
        total_mse += metrics["mse"] * bsz
        total_grad += metrics["grad_mse"] * bsz
        max_drift = max(max_drift, drift)
        n_samples += bsz

    return {
        "loss": total_loss / max(1, n_samples),
        "mse": total_mse / max(1, n_samples),
        "grad_mse": total_grad / max(1, n_samples),
        "max_drift": max_drift,
    }


@torch.no_grad()
def evaluate_full_horizon(
    model: torch.nn.Module,
    trajectories: torch.Tensor,
    deltas: torch.Tensor,
    history_steps: int,
    device: torch.device,
) -> tuple[float, float]:
    """Autoregressively roll out across the entire validation trajectory horizon (T - M steps)."""
    model.eval()
    trajs = trajectories.to(device).float()
    deltas_d = deltas.to(device).float()

    init_history = trajs[:, :history_steps]  # (N_val, M, 2, Nx)
    gt_future = trajs[:, history_steps:]     # (N_val, T - M, 2, Nx)
    horizon = gt_future.shape[1]

    pred_future = model.rollout(init_history, deltas_d, steps=horizon)
    full_mse = torch.mean((pred_future - gt_future) ** 2).item()
    full_drift = conservation_drift(pred_future, init_history[:, -1]).item()
    return full_mse, full_drift


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Neural Hydrodynamics FNO on XXZ trajectories.")
    parser.add_argument("--model", type=str, default="flux", choices=["flux", "unconstrained"])
    parser.add_argument("--history-steps", type=int, default=1, help="Memory window M (e.g. 1 or 4).")
    parser.add_argument("--rollout-steps", type=int, default=8, help="Autoregressive training horizon K.")
    parser.add_argument("--modes", type=int, default=12, help="Number of retained Fourier modes.")
    parser.add_argument("--width", type=int, default=32, help="Hidden channel width.")
    parser.add_argument("--num-layers", type=int, default=4, help="Number of FNO blocks.")
    parser.add_argument("--grad-weight", type=float, default=0.2, help="Sobolev spatial-gradient weight.")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--no-augment", action="store_true", help="Disable exact P x Z2 symmetry augmentation.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--save-name", type=str, default="", help="Optional custom checkpoint filename.")
    parser.add_argument("--smoke-test", action="store_true", help="Quick 5-epoch CPU verification run.")
    args = parser.parse_args()

    if args.smoke_test:
        args.epochs = 5
        args.batch_size = 16
        args.rollout_steps = 6

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = PROJECT_ROOT / args.data_dir
    train_blob = torch.load(data_dir / "train.pt", map_location="cpu", weights_only=True)
    val_blob = torch.load(data_dir / "val.pt", map_location="cpu", weights_only=True)

    dt_macro = float(train_blob["dt_macro"])
    dx_macro = float(train_blob["dx_macro"])

    train_ds = HydroTrajectoryDataset(
        trajectories=train_blob["trajectories"],
        deltas=train_blob["deltas"],
        history_steps=args.history_steps,
        rollout_steps=args.rollout_steps,
    )
    val_ds = HydroTrajectoryDataset(
        trajectories=val_blob["trajectories"],
        deltas=val_blob["deltas"],
        history_steps=args.history_steps,
        rollout_steps=args.rollout_steps,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model_config = {
        "history_steps": args.history_steps,
        "modes": args.modes,
        "width": args.width,
        "num_layers": args.num_layers,
        "dt_macro": dt_macro,
        "dx_macro": dx_macro,
    }
    model = build_model(args.model, **model_config).to(device)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    criterion = SobolevRolloutLoss(dx=dx_macro, grad_weight=args.grad_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    ckpt_dir = PROJECT_ROOT / args.ckpt_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_name = args.save_name if args.save_name else f"{args.model}_M{args.history_steps}_best.pt"
    ckpt_path = ckpt_dir / ckpt_name

    print(
        f"Training {args.model.upper()} FNO (M={args.history_steps}, K={args.rollout_steps}) "
        f"on {device} | params={num_params:,} | windows={len(train_ds):,}"
    )

    best_val_loss = float("inf")
    best_epoch = 0
    best_full_mse = float("inf")
    history_log: list[dict[str, float]] = []
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_mse_sum = 0.0
        n_train = 0

        for history, targets, delta in train_loader:
            history = history.to(device)
            targets = targets.to(device)
            delta = delta.to(device)

            if not args.no_augment:
                history, targets = _augment_xxz_symmetries(history, targets)

            optimizer.zero_grad(set_to_none=True)
            preds = model.rollout(history, delta, steps=args.rollout_steps)
            loss, metrics = criterion(preds, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            bsz = history.shape[0]
            train_loss_sum += metrics["loss"] * bsz
            train_mse_sum += metrics["mse"] * bsz
            n_train += bsz

        scheduler.step()

        train_loss = train_loss_sum / max(1, n_train)
        train_mse = train_mse_sum / max(1, n_train)
        val_metrics = evaluate_rollout(model, val_loader, criterion, args.rollout_steps, device)
        full_mse, full_drift = evaluate_full_horizon(
            model, val_blob["trajectories"], val_blob["deltas"], args.history_steps, device
        )

        record = {
            "epoch": float(epoch),
            "train_loss": train_loss,
            "train_mse": train_mse,
            "val_loss": val_metrics["loss"],
            "val_mse": val_metrics["mse"],
            "val_full_mse": full_mse,
            "val_max_drift": full_drift,
        }
        history_log.append(record)

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            best_full_mse = full_mse
            torch.save(
                {
                    "model_type": args.model,
                    "model_config": model_config,
                    "model_state_dict": model.state_dict(),
                    "history_steps": args.history_steps,
                    "rollout_steps": args.rollout_steps,
                    "dt_macro": dt_macro,
                    "dx_macro": dx_macro,
                    "best_epoch": best_epoch,
                    "best_val_loss": best_val_loss,
                    "best_full_rollout_mse": best_full_mse,
                    "train_history": history_log,
                },
                ckpt_path,
            )

        log_every = 1 if args.smoke_test else max(1, args.epochs // 10)
        if epoch == 1 or epoch % log_every == 0 or epoch == args.epochs:
            lr_now = scheduler.get_last_lr()[0]
            elapsed = time.time() - t0
            print(
                f"[Epoch {epoch:3d}/{args.epochs}] "
                f"train_H1={train_loss:.4e} | val_H1={val_metrics['loss']:.4e} | "
                f"full_MSE={full_mse:.4e} | max|d<u>|={full_drift:.2e} | "
                f"lr={lr_now:.2e} | {elapsed:.1f}s"
            )

    print(
        f"\nBest checkpoint saved to {ckpt_path} "
        f"(epoch {best_epoch}, val_H1={best_val_loss:.4e}, full_MSE={best_full_mse:.4e})"
    )


if __name__ == "__main__":
    main()