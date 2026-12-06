"""
Neural operators and PDE baselines for coarse-grained XXZ spin-chain hydrodynamics:
  - FluxFormFNO1D ('flux'): conservative 1D FNO predicting staggered bond fluxes j_{i+1/2}.
  - UnconstrainedFNO1D ('unconstrained' / 'projected'): cell-centered du/dt FNO, optionally
    projected to zero spatial mean for global-only conservation.
  - LocalConstitutiveNet ('local'): strictly local neural PDE j_{i+1/2} = -D_theta(u, delta) d_x u.
  - LinearFickBaseline: closed-form least-squares fit of a 2x2 diffusivity matrix D(delta).
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv1d(nn.Module):
    """1D periodic Fourier layer truncating at `modes` lowest wavenumbers (real/imag stored explicitly)."""

    def __init__(self, in_channels: int, out_channels: int, modes: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes

        scale = 1.0 / math.sqrt(in_channels * out_channels)
        self.weight_real = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes))
        self.weight_imag = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, _, nx = x.shape
        x_ft = torch.fft.rfft(x, dim=-1)

        k_max = min(self.modes, x_ft.shape[-1])
        weight = torch.complex(
            self.weight_real[:, :, :k_max],
            self.weight_imag[:, :, :k_max],
        ).to(dtype=x_ft.dtype)

        out_ft = torch.zeros(
            (batch_size, self.out_channels, x_ft.shape[-1]),
            dtype=x_ft.dtype,
            device=x.device,
        )
        out_ft[:, :, :k_max] = torch.einsum("bik,iok->bok", x_ft[:, :, :k_max], weight)
        return torch.fft.irfft(out_ft, n=nx, dim=-1)


class _FNOBlock1D(nn.Module):
    """Residual FNO block with FiLM conditioning on delta."""

    def __init__(self, width: int, modes: int, cond_dim: int) -> None:
        super().__init__()
        self.spectral = SpectralConv1d(width, width, modes)
        self.pointwise = nn.Conv1d(width, width, kernel_size=1)
        self.film = nn.Linear(cond_dim, 2 * width)
        nn.init.normal_(self.film.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.film.bias)

    def forward(self, x: torch.Tensor, cond_emb: torch.Tensor) -> torch.Tensor:
        h = self.spectral(x) + self.pointwise(x)
        gamma, beta = self.film(cond_emb).chunk(2, dim=-1)
        h = (1.0 + gamma.unsqueeze(-1)) * h + beta.unsqueeze(-1)
        return x + F.gelu(h)


class _ConditionedFNOBackbone1D(nn.Module):
    """Delta-conditioned 1D FNO trunk shared by FluxFormFNO1D and UnconstrainedFNO1D."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        modes: int = 12,
        width: int = 32,
        num_layers: int = 4,
    ) -> None:
        super().__init__()
        self.delta_mlp = nn.Sequential(
            nn.Linear(1, width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
        )
        self.lift = nn.Conv1d(in_channels + 1, width, kernel_size=1)
        self.blocks = nn.ModuleList(
            [_FNOBlock1D(width=width, modes=modes, cond_dim=width) for _ in range(num_layers)]
        )
        self.proj = nn.Sequential(
            nn.Conv1d(width, width, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(width, out_channels, kernel_size=1),
        )
        nn.init.zeros_(self.proj[-1].bias)
        self.proj[-1].weight.data.mul_(0.01)

    def forward(self, features: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        batch_size, _, nx = features.shape
        delta_norm = delta.view(batch_size, 1).to(dtype=features.dtype) - 1.5
        cond_emb = self.delta_mlp(delta_norm)

        delta_channel = delta_norm.unsqueeze(-1).expand(batch_size, 1, nx)
        h = self.lift(torch.cat([features, delta_channel], dim=1))
        for block in self.blocks:
            h = block(h, cond_emb)
        return self.proj(h)


def _prepare_inputs(
    history: torch.Tensor,
    delta: torch.Tensor | float,
    expected_history: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if history.ndim != 4 or history.shape[2] != 2:
        raise ValueError(f"Expected history of shape (B, M, 2, Nx), got {tuple(history.shape)}.")
    batch_size, m_steps, _, _ = history.shape
    if m_steps != expected_history:
        raise ValueError(f"Model expects history_steps={expected_history}, got M={m_steps}.")

    if not isinstance(delta, torch.Tensor):
        delta_tensor = torch.full((batch_size,), float(delta), device=history.device, dtype=history.dtype)
    elif delta.ndim == 0:
        delta_tensor = delta.expand(batch_size).to(device=history.device, dtype=history.dtype)
    else:
        if delta.shape != (batch_size,):
            raise ValueError(f"Expected delta of shape ({batch_size},), got {tuple(delta.shape)}.")
        delta_tensor = delta.to(device=history.device, dtype=history.dtype)

    return history, delta_tensor


class FluxFormFNO1D(nn.Module):
    """
    Conservative 1D FNO mapping history (B, M, 2, Nx) to staggered fluxes j_{i+1/2} = [j^z, j^E]
    and updating u_i(t + dt) = u_i(t) - (dt / dx) (j_{i+1/2} - j_{i-1/2}).
    """

    supports_flux_supervision = True

    def __init__(
        self,
        history_steps: int = 1,
        modes: int = 12,
        width: int = 32,
        num_layers: int = 4,
        dt_macro: float = 0.5,
        dx_macro: float = 2.0,
    ) -> None:
        super().__init__()
        self.history_steps = history_steps
        self.modes = modes
        self.width = width
        self.num_layers = num_layers
        self.dt_macro = float(dt_macro)
        self.dx_macro = float(dx_macro)

        self.backbone = _ConditionedFNOBackbone1D(
            in_channels=4 * history_steps,
            out_channels=2,
            modes=modes,
            width=width,
            num_layers=num_layers,
        )

    def _build_staggered_bond_features(self, history: torch.Tensor, dx: float) -> torch.Tensor:
        batch_size, m_steps, _, nx = history.shape
        u_next = torch.roll(history, shifts=-1, dims=-1)
        u_face = 0.5 * (history + u_next)
        du_dx_face = (u_next - history) / dx
        return torch.cat([u_face, du_dx_face], dim=2).reshape(batch_size, m_steps * 4, nx)

    def predict_flux(
        self,
        history: torch.Tensor,
        delta: torch.Tensor | float,
        dx: float | None = None,
    ) -> torch.Tensor:
        """Predict bond currents j_{i+1/2} of shape (B, 2, Nx) on bonds (i, (i + 1) mod Nx)."""
        history, delta_t = _prepare_inputs(history, delta, self.history_steps)
        dx_val = self.dx_macro if dx is None else float(dx)
        return self.backbone(self._build_staggered_bond_features(history, dx=dx_val), delta_t)

    def forward(
        self,
        history: torch.Tensor,
        delta: torch.Tensor | float,
        dt: float | None = None,
        dx: float | None = None,
        return_flux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        dt_val = self.dt_macro if dt is None else float(dt)
        dx_val = self.dx_macro if dx is None else float(dx)

        flux_right = self.predict_flux(history, delta, dx=dx_val)
        flux_left = torch.roll(flux_right, shifts=1, dims=-1)
        u_next = history[:, -1] - dt_val * (flux_right - flux_left) / dx_val
        return (u_next, flux_right) if return_flux else u_next

    def rollout(
        self,
        history: torch.Tensor,
        delta: torch.Tensor | float,
        steps: int,
        dt: float | None = None,
        dx: float | None = None,
        return_fluxes: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        history, delta_t = _prepare_inputs(history, delta, self.history_steps)
        buf = history
        preds, fluxes = [], []
        for _ in range(steps):
            u_next, flux = self.forward(buf, delta_t, dt=dt, dx=dx, return_flux=True)
            preds.append(u_next)
            fluxes.append(flux)
            buf = torch.cat([buf[:, 1:], u_next.unsqueeze(1)], dim=1)
        pred_traj = torch.stack(preds, dim=1)
        return (pred_traj, torch.stack(fluxes, dim=1)) if return_fluxes else pred_traj


class UnconstrainedFNO1D(nn.Module):
    """
    Parameter-matched cell-centered FNO baseline predicting u(t + dt) = u(t) + dt * f_theta.
    Setting `project_mean=True` subtracts the spatial mean of f_theta, enforcing global
    conservation without local flux continuity.
    """

    supports_flux_supervision = False

    def __init__(
        self,
        history_steps: int = 1,
        modes: int = 12,
        width: int = 32,
        num_layers: int = 4,
        dt_macro: float = 0.5,
        dx_macro: float = 2.0,
        project_mean: bool = False,
    ) -> None:
        super().__init__()
        self.history_steps = history_steps
        self.modes = modes
        self.width = width
        self.num_layers = num_layers
        self.dt_macro = float(dt_macro)
        self.dx_macro = float(dx_macro)
        self.project_mean = bool(project_mean)

        self.backbone = _ConditionedFNOBackbone1D(
            in_channels=4 * history_steps,
            out_channels=2,
            modes=modes,
            width=width,
            num_layers=num_layers,
        )

    def _build_cell_features(self, history: torch.Tensor, dx: float) -> torch.Tensor:
        batch_size, m_steps, _, nx = history.shape
        u_right = torch.roll(history, shifts=-1, dims=-1)
        u_left = torch.roll(history, shifts=1, dims=-1)
        du_dx = (u_right - u_left) / (2.0 * dx)
        return torch.cat([history, du_dx], dim=2).reshape(batch_size, m_steps * 4, nx)

    def forward(
        self,
        history: torch.Tensor,
        delta: torch.Tensor | float,
        dt: float | None = None,
        dx: float | None = None,
    ) -> torch.Tensor:
        history, delta_t = _prepare_inputs(history, delta, self.history_steps)
        dt_val = self.dt_macro if dt is None else float(dt)
        dx_val = self.dx_macro if dx is None else float(dx)

        du_dt = self.backbone(self._build_cell_features(history, dx=dx_val), delta_t)
        if self.project_mean:
            du_dt = du_dt - du_dt.mean(dim=-1, keepdim=True)
        return history[:, -1] + dt_val * du_dt

    def rollout(
        self,
        history: torch.Tensor,
        delta: torch.Tensor | float,
        steps: int,
        dt: float | None = None,
        dx: float | None = None,
        return_fluxes: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, None]:
        history, delta_t = _prepare_inputs(history, delta, self.history_steps)
        buf = history
        preds = []
        for _ in range(steps):
            u_next = self.forward(buf, delta_t, dt=dt, dx=dx)
            preds.append(u_next)
            buf = torch.cat([buf[:, 1:], u_next.unsqueeze(1)], dim=1)
        pred_traj = torch.stack(preds, dim=1)
        return (pred_traj, None) if return_fluxes else pred_traj


class LocalConstitutiveNet(nn.Module):
    """
    Strictly local nonlinear PDE baseline: a pointwise (1x1-conv) MLP maps bond-averaged state
    u_{i+1/2} and delta to a 2x2 diffusivity matrix D_theta(u_{i+1/2}, delta), producing flux
        j_{i+1/2} = -D_theta(u_{i+1/2}, delta) * (u_{i+1}(t) - u_i(t)) / dx,
    evolved with `substeps` explicit finite-volume sub-steps per macroscopic step (matching
    LinearFickBaseline) and exact 2x2 parabolic Euler stability.
    """

    supports_flux_supervision = True

    def __init__(
        self,
        history_steps: int = 1,
        width: int = 64,
        num_layers: int = 3,
        dt_macro: float = 0.5,
        dx_macro: float = 2.0,
        substeps: int = 4,
        **_ignored,
    ) -> None:
        super().__init__()
        if substeps < 1:
            raise ValueError(f"substeps must be >= 1, got {substeps}.")
        self.history_steps = history_steps
        self.width = width
        self.num_layers = num_layers
        self.dt_macro = float(dt_macro)
        self.dx_macro = float(dx_macro)
        self.substeps = int(substeps)

        layers: list[nn.Module] = [nn.Conv1d(2 * history_steps + 1, width, kernel_size=1), nn.GELU()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Conv1d(width, width, kernel_size=1), nn.GELU()])
        layers.append(nn.Conv1d(width, 4, kernel_size=1))
        self.mlp = nn.Sequential(*layers)

        nn.init.zeros_(self.mlp[-1].bias)
        self.mlp[-1].weight.data.mul_(0.01)
        dt_sub = self.dt_macro / self.substeps
        cfl_limit = 0.45 * (self.dx_macro ** 2) / dt_sub
        p0 = min(max(min(1.0, 0.25 * cfl_limit) / cfl_limit, 1e-3), 0.5)
        init_logit = math.log(p0 / (1.0 - p0))
        with torch.no_grad():
            self.mlp[-1].bias.copy_(torch.tensor([init_logit, 0.0, 0.0, 0.0]))

    def predict_diffusivity(
        self,
        history: torch.Tensor,
        delta: torch.Tensor | float,
        dt: float | None = None,
        dx: float | None = None,
    ) -> torch.Tensor:
        """
        Predict CFL-stable parabolic 2x2 diffusivity matrices D_theta of shape (B, 2, 2, Nx) on
        faces i+1/2. Parameterizes D = m I + A via half-trace m in (0, cfl_limit) and traceless
        part A = [[delta_d, d01], [d10, -delta_d]] with eigenvalue split sqrt(|delta_d^2 + d01*d10|)
        smoothly bounded below min(m, cfl_limit - m). Allows negative diagonal entries (e.g.
        D_mm < 0 under strong spin-energy coupling when d01*d10 < 0) and arbitrary off-diagonal
        asymmetry while guaranteeing Re(lambda_i) > 0 and explicit-Euler Von Neumann stability.
        """
        history, delta_t = _prepare_inputs(history, delta, self.history_steps)
        batch_size, m_steps, _, nx = history.shape
        dt_val = self.dt_macro if dt is None else float(dt)
        dx_val = self.dx_macro if dx is None else float(dx)
        dt_sub = dt_val / self.substeps
        cfl_limit = 0.45 * (dx_val ** 2) / dt_sub

        u_face = 0.5 * (history + torch.roll(history, shifts=-1, dims=-1))
        delta_ch = (delta_t.view(batch_size, 1, 1) - 1.5).expand(batch_size, 1, nx)
        inp = torch.cat([u_face.reshape(batch_size, 2 * m_steps, nx), delta_ch], dim=1)

        raw = self.mlp(inp).reshape(batch_size, 4, nx)
        m = cfl_limit * torch.sigmoid(raw[:, 0])
        r_max = 0.99 * torch.minimum(m, cfl_limit - m)

        delta_d = raw[:, 1]
        d01 = raw[:, 2]
        d10 = raw[:, 3]

        disc = delta_d * delta_d + d01 * d10
        s = torch.sqrt(disc.abs() + 1e-12)
        ratio = s / torch.clamp(r_max, min=1e-12)
        scale = torch.where(ratio > 1e-4, torch.tanh(ratio) / ratio, 1.0 - (ratio * ratio) / 3.0)

        delta_s = delta_d * scale
        d01_s = d01 * scale
        d10_s = d10 * scale
        d_mat = torch.stack([m + delta_s, d01_s, d10_s, m - delta_s], dim=1)
        return d_mat.reshape(batch_size, 2, 2, nx)

    def predict_flux(
        self,
        history: torch.Tensor,
        delta: torch.Tensor | float,
        dt: float | None = None,
        dx: float | None = None,
    ) -> torch.Tensor:
        history, delta_t = _prepare_inputs(history, delta, self.history_steps)
        dx_val = self.dx_macro if dx is None else float(dx)
        d_mat = self.predict_diffusivity(history, delta_t, dt=dt, dx=dx_val)
        u_curr = history[:, -1]
        du_dx = (torch.roll(u_curr, shifts=-1, dims=-1) - u_curr) / dx_val
        return -torch.einsum("bcij,bj->bci", d_mat, du_dx) if du_dx.ndim == 2 else -torch.einsum("badx,bdx->bax", d_mat, du_dx)

    def forward(
        self,
        history: torch.Tensor,
        delta: torch.Tensor | float,
        dt: float | None = None,
        dx: float | None = None,
        return_flux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        history, delta_t = _prepare_inputs(history, delta, self.history_steps)
        dt_val = self.dt_macro if dt is None else float(dt)
        dx_val = self.dx_macro if dx is None else float(dx)
        dt_sub = dt_val / self.substeps

        cur = history[:, -1]
        prefix = history[:, :-1]
        flux_acc = None
        for _ in range(self.substeps):
            sub_hist = torch.cat([prefix, cur.unsqueeze(1)], dim=1) if self.history_steps > 1 else cur.unsqueeze(1)
            flux_s = self.predict_flux(sub_hist, delta_t, dt=dt_val, dx=dx_val)
            flux_acc = flux_s if flux_acc is None else (flux_acc + flux_s)
            cur = cur - dt_sub * (flux_s - torch.roll(flux_s, shifts=1, dims=-1)) / dx_val

        mean_flux = flux_acc / self.substeps
        return (cur, mean_flux) if return_flux else cur

    def rollout(
        self,
        history: torch.Tensor,
        delta: torch.Tensor | float,
        steps: int,
        dt: float | None = None,
        dx: float | None = None,
        return_fluxes: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        history, delta_t = _prepare_inputs(history, delta, self.history_steps)
        buf = history
        preds, fluxes = [], []
        for _ in range(steps):
            u_next, flux = self.forward(buf, delta_t, dt=dt, dx=dx, return_flux=True)
            preds.append(u_next)
            fluxes.append(flux)
            buf = torch.cat([buf[:, 1:], u_next.unsqueeze(1)], dim=1)
        pred_traj = torch.stack(preds, dim=1)
        return (pred_traj, torch.stack(fluxes, dim=1)) if return_fluxes else pred_traj


class LinearFickBaseline(nn.Module):
    """
    Linear coupled diffusion baseline j = -D(delta) d_x u, where D(delta) = D_0 + D_1 s + D_2 s^2
    (s = delta - 1.5, 12 scalar parameters) is fit by closed-form least squares on training data,
    and evolved with sub-stepped finite-volume continuity.
    """

    def __init__(self, dt_macro: float = 0.5, dx_macro: float = 2.0, substeps: int = 4) -> None:
        super().__init__()
        self.dt_macro = float(dt_macro)
        self.dx_macro = float(dx_macro)
        self.substeps = int(substeps)
        self.register_buffer("poly_weights", torch.zeros(3, 2, 2))  # (degree, out_ch, in_ch)

    @staticmethod
    def _delta_basis(delta: torch.Tensor) -> torch.Tensor:
        s = delta - 1.5
        return torch.stack([torch.ones_like(s), s, s * s], dim=-1)  # (..., 3)

    def diffusivity(self, delta: torch.Tensor) -> torch.Tensor:
        basis = self._delta_basis(delta).to(dtype=self.poly_weights.dtype)
        return torch.einsum("...p,pab->...ab", basis, self.poly_weights)

    @torch.no_grad()
    def fit(
        self,
        trajectories: torch.Tensor,
        deltas: torch.Tensor,
        fluxes: torch.Tensor | None = None,
    ) -> "LinearFickBaseline":
        """Fit D(delta) from (N, T, 2, Nx) trajectories and optional (N, T-1, 2, Nx) fluxes."""
        u_mid = 0.5 * (trajectories[:, :-1] + trajectories[:, 1:]).double()
        du_dx = (torch.roll(u_mid, shifts=-1, dims=-1) - u_mid) / self.dx_macro  # (N, T-1, 2, Nx)
        basis = self._delta_basis(deltas.double())[:, None, None, :]             # (N, 1, 1, 3)

        if fluxes is not None:
            # j = -sum_{p, b} W_{p, a, b} * (basis_p * du_dx_b)
            features = -(du_dx.permute(0, 1, 3, 2).unsqueeze(-2) * basis.unsqueeze(-1)).reshape(-1, 6)
            targets = fluxes.double().permute(0, 1, 3, 2).reshape(-1, 2)
        else:
            # du/dt = +sum_{p, b} W_{p, a, b} * (basis_p * d_xx u_b)
            d_xx = (du_dx - torch.roll(du_dx, shifts=1, dims=-1)) / self.dx_macro
            features = (d_xx.permute(0, 1, 3, 2).unsqueeze(-2) * basis.unsqueeze(-1)).reshape(-1, 6)
            du_dt = ((trajectories[:, 1:] - trajectories[:, :-1]).double() / self.dt_macro)
            targets = du_dt.permute(0, 1, 3, 2).reshape(-1, 2)

        sol = torch.linalg.lstsq(features, targets).solution  # (6, 2) -> (3, 2_in, 2_out)
        w = sol.reshape(3, 2, 2).permute(0, 2, 1).contiguous()
        self.poly_weights.copy_(w.to(dtype=self.poly_weights.dtype, device=self.poly_weights.device))
        return self

    def forward(
        self, u: torch.Tensor, delta: torch.Tensor, return_flux: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        d_mat = self.diffusivity(delta.to(device=u.device, dtype=u.dtype))  # (B, 2, 2)
        dt_sub = self.dt_macro / self.substeps
        cur = u
        flux_acc = None
        for _ in range(self.substeps):
            du_dx = (torch.roll(cur, shifts=-1, dims=-1) - cur) / self.dx_macro
            flux = -torch.einsum("bij,bjx->bix", d_mat, du_dx)
            flux_acc = flux if flux_acc is None else (flux_acc + flux)
            cur = cur - dt_sub * (flux - torch.roll(flux, shifts=1, dims=-1)) / self.dx_macro
        return (cur, flux_acc / self.substeps) if return_flux else cur

    def rollout(
        self,
        history: torch.Tensor,
        delta: torch.Tensor | float,
        steps: int,
        return_fluxes: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        history, delta_t = _prepare_inputs(history, delta, history.shape[1])
        cur = history[:, -1]
        preds, fluxes = [], []
        for _ in range(steps):
            cur, flux = self.forward(cur, delta_t, return_flux=True)
            preds.append(cur)
            fluxes.append(flux)
        pred_traj = torch.stack(preds, dim=1)
        return (pred_traj, torch.stack(fluxes, dim=1)) if return_fluxes else pred_traj


def build_model(model_type: str, **kwargs) -> nn.Module:
    kind = model_type.lower().strip()
    if kind == "flux":
        return FluxFormFNO1D(**kwargs)
    if kind == "unconstrained":
        return UnconstrainedFNO1D(project_mean=False, **kwargs)
    if kind == "projected":
        return UnconstrainedFNO1D(project_mean=True, **kwargs)
    if kind == "local":
        return LocalConstitutiveNet(**kwargs)
    raise ValueError(f"Unknown model_type '{model_type}'. Choose 'flux', 'unconstrained', 'projected', or 'local'.")
