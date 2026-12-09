"""
Neural operators and PDE baselines for coarse-grained XXZ spin-chain hydrodynamics:
  - FluxFormFNO1D ('flux'): conservative 1D FNO predicting staggered bond fluxes j_{i+1/2}.
  - FluxFormStencilCNN1D ('stencil'): strictly local conservative 1D CNN predicting j_{i+1/2}.
  - UnconstrainedFNO1D ('unconstrained' / 'projected'): cell-centered du/dt FNO, optionally
    projected to zero spatial mean for global-only conservation.
  - LocalConstitutiveNet ('local'): strictly local neural PDE j_{i+1/2} = -D_theta(u, delta) d_x u.
  - GreenKuboPDEBaseline: zero-parameter local hydrodynamic PDE j = -D^{GK}(u, delta) d_x u.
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


class _StencilBlock1D(nn.Module):
    """Strictly local periodic 1D convolutional residual block with FiLM conditioning on delta."""

    def __init__(self, width: int, kernel_size: int = 3, cond_dim: int | None = None) -> None:
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}.")
        c_dim = width if cond_dim is None else cond_dim
        self.conv = nn.Conv1d(
            width, width, kernel_size=kernel_size, padding=kernel_size // 2, padding_mode="circular"
        )
        self.pointwise = nn.Conv1d(width, width, kernel_size=1)
        self.film = nn.Linear(c_dim, 2 * width)
        nn.init.normal_(self.film.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.film.bias)

    def forward(self, x: torch.Tensor, cond_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv(x) + self.pointwise(x)
        gamma, beta = self.film(cond_emb).chunk(2, dim=-1)
        h = (1.0 + gamma.unsqueeze(-1)) * h + beta.unsqueeze(-1)
        return x + F.gelu(h)


class _ConditionedFNOBackbone1D(nn.Module):
    """Delta-conditioned 1D residual backbone shared by FNO and Stencil CNN models."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        modes: int = 12,
        width: int = 32,
        num_layers: int = 4,
        block_factory=None,
    ) -> None:
        super().__init__()
        self.delta_mlp = nn.Sequential(
            nn.Linear(1, width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
        )
        self.lift = nn.Conv1d(in_channels + 1, width, kernel_size=1)
        if block_factory is None:
            blocks = [_FNOBlock1D(width=width, modes=modes, cond_dim=width) for _ in range(num_layers)]
        else:
            blocks = [block_factory() for _ in range(num_layers)]
        self.blocks = nn.ModuleList(blocks)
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


class _BaseFluxFormModel(nn.Module):
    """Shared staggered-flux finite-volume interface for conservative neural flux operators."""

    supports_flux_supervision = True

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


class FluxFormFNO1D(_BaseFluxFormModel):
    """
    Conservative 1D FNO mapping history (B, M, 2, Nx) to staggered fluxes j_{i+1/2} = [j^z, j^E]
    and updating u_i(t + dt) = u_i(t) - (dt / dx) (j_{i+1/2} - j_{i-1/2}).
    """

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


class FluxFormStencilCNN1D(_BaseFluxFormModel):
    """
    Strictly local conservative 1D CNN mapping staggered bond features to fluxes j_{i+1/2}.
    Matches FluxFormFNO1D's capacity (~108k params at width=64, num_layers=4, kernel_size=3)
    without global Fourier modes, isolating spatial non-locality from higher-order gradient terms.
    """

    def __init__(
        self,
        history_steps: int = 1,
        width: int = 64,
        num_layers: int = 4,
        kernel_size: int = 3,
        dt_macro: float = 0.5,
        dx_macro: float = 2.0,
        **_ignored,
    ) -> None:
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}.")
        self.history_steps = history_steps
        self.width = width
        self.num_layers = num_layers
        self.kernel_size = int(kernel_size)
        self.dt_macro = float(dt_macro)
        self.dx_macro = float(dx_macro)

        self.backbone = _ConditionedFNOBackbone1D(
            in_channels=4 * history_steps,
            out_channels=2,
            width=width,
            num_layers=num_layers,
            block_factory=lambda: _StencilBlock1D(
                width=width, kernel_size=self.kernel_size, cond_dim=width
            ),
        )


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


def _interp_2d_regular(
    grid: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> torch.Tensor:
    """Bilinear interpolation on grid (B, Nx_g, Ny_g) at batched query points x, y (B, Nx)."""
    b_size = grid.shape[0]
    nx_g, ny_g = grid.shape[1], grid.shape[2]
    dx_g = (x_max - x_min) / max(1, nx_g - 1)
    dy_g = (y_max - y_min) / max(1, ny_g - 1)
    tx = torch.clamp((x - x_min) / dx_g, 0.0, float(nx_g - 1) - 1e-7)
    ty = torch.clamp((y - y_min) / dy_g, 0.0, float(ny_g - 1) - 1e-7)
    ix, iy = tx.long(), ty.long()
    wx = tx - ix.to(tx.dtype)
    wy = ty - iy.to(ty.dtype)
    b_idx = torch.arange(b_size, device=grid.device).unsqueeze(1)
    return (
        (1.0 - wx) * (1.0 - wy) * grid[b_idx, ix, iy]
        + wx * (1.0 - wy) * grid[b_idx, ix + 1, iy]
        + (1.0 - wx) * wy * grid[b_idx, ix, iy + 1]
        + wx * wy * grid[b_idx, ix + 1, iy + 1]
    )


def _interp_2d_nonuniform(
    grid: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    xs: torch.Tensor,
    ys: torch.Tensor,
) -> torch.Tensor:
    """Bilinear interpolation on grid (B, N_b, N_f, 2, 2) at batched points x, y (B, Nx)."""
    b_size = grid.shape[0]
    xc = torch.clamp(x, xs[0], xs[-1])
    yc = torch.clamp(y, ys[0], ys[-1])
    ix = torch.clamp(torch.searchsorted(xs, xc, right=True) - 1, 0, xs.shape[0] - 2)
    iy = torch.clamp(torch.searchsorted(ys, yc, right=True) - 1, 0, ys.shape[0] - 2)
    wx = (xc - xs[ix]) / torch.clamp(xs[ix + 1] - xs[ix], min=1e-12)
    wy = (yc - ys[iy]) / torch.clamp(ys[iy + 1] - ys[iy], min=1e-12)
    wx_ = wx[..., None, None]
    wy_ = wy[..., None, None]
    b_idx = torch.arange(b_size, device=grid.device).unsqueeze(1)
    return (
        (1.0 - wx_) * (1.0 - wy_) * grid[b_idx, ix, iy]
        + wx_ * (1.0 - wy_) * grid[b_idx, ix + 1, iy]
        + (1.0 - wx_) * wy_ * grid[b_idx, ix, iy + 1]
        + wx_ * wy_ * grid[b_idx, ix + 1, iy + 1]
    )


class GreenKuboPDEBaseline(nn.Module):
    """
    Zero-parameter first-principles local hydrodynamic PDE closure:
        j_{i+1/2} = -D^{GK}(u_{i+1/2}, delta) * (u_{i+1} - u_i) / dx,
    where (m^z, e) is inverted to local equilibrium (beta, |B|) via the exact S^2 transfer
    operator and D^{GK}(beta, |B|, delta) is interpolated from an equilibrium Green-Kubo table.
    """

    supports_flux_supervision = False

    def __init__(
        self,
        table: dict[str, torch.Tensor],
        dt_macro: float = 0.5,
        dx_macro: float = 2.0,
        substeps: int = 8,
    ) -> None:
        super().__init__()
        if substeps < 1:
            raise ValueError(f"substeps must be >= 1, got {substeps}.")
        self.history_steps = 1
        self.dt_macro = float(dt_macro)
        self.dx_macro = float(dx_macro)
        self.substeps = int(substeps)

        required = (
            "deltas", "betas", "fields", "d_table",
            "thermo_betas", "thermo_fields", "mz_mesh", "e_mesh",
            "dmz_db", "dmz_df", "de_db", "de_df",
        )
        for key in required:
            if key not in table:
                raise KeyError(f"Missing key '{key}' in Green-Kubo lookup table.")
            self.register_buffer(key, torch.as_tensor(table[key], dtype=torch.float32).clone())

    @classmethod
    def build_lookup_table(
        cls,
        deltas: tuple[float, ...] | list[float],
        betas: tuple[float, ...] | list[float],
        fields: tuple[float, ...] | list[float],
        gk_cfg: dict,
        device: torch.device | str = "cpu",
        seed: int = 7000,
    ) -> dict[str, torch.Tensor]:
        """Precompute exact thermodynamic inversion meshes and equilibrium Green-Kubo D^{GK}."""
        from src.diagnostics import estimate_green_kubo
        from src.thermo import homogeneous_thermo

        deltas_t = torch.as_tensor(deltas, dtype=torch.float64)
        betas_t = torch.as_tensor(betas, dtype=torch.float64)
        fields_t = torch.as_tensor(fields, dtype=torch.float64)
        for name, arr in (("deltas", deltas_t), ("betas", betas_t), ("fields", fields_t)):
            if arr.ndim != 1 or arr.shape[0] < 2 or not torch.all(arr[1:] > arr[:-1]):
                raise ValueError(f"{name} must be strictly ascending 1D sequence of length >= 2.")
        if abs(float(fields_t[0].item())) > 1e-12:
            raise ValueError(f"fields[0] must be 0.0 for Z_2 spin-flip symmetry, got {fields_t[0].item()}.")

        thermo_betas = torch.linspace(0.05, 2.8, 48, dtype=torch.float64)
        thermo_fields = torch.linspace(0.0, 3.0, 48, dtype=torch.float64)
        db_th = float(thermo_betas[1] - thermo_betas[0])
        df_th = float(thermo_fields[1] - thermo_fields[0])
        bb, ff = torch.meshgrid(thermo_betas, thermo_fields, indexing="ij")

        mz_meshes, e_meshes, dmz_dbs, dmz_dfs, de_dbs, de_dfs = [], [], [], [], [], []
        for d_val in deltas_t.tolist():
            th = homogeneous_thermo(bb, ff, float(d_val), n_quad=64)
            mz_g, e_g = th["mz"], th["e"]
            mz_meshes.append(mz_g)
            e_meshes.append(e_g)
            dmz_dbs.append(torch.gradient(mz_g, spacing=db_th, dim=0)[0])
            dmz_dfs.append(torch.gradient(mz_g, spacing=df_th, dim=1)[0])
            de_dbs.append(torch.gradient(e_g, spacing=db_th, dim=0)[0])
            de_dfs.append(torch.gradient(e_g, spacing=df_th, dim=1)[0])

        n_d, n_b, n_f = len(deltas_t), len(betas_t), len(fields_t)
        d_table = torch.zeros((n_d, n_b, n_f, 2, 2), dtype=torch.float64)
        idx = 0
        for i_d, d_val in enumerate(deltas_t.tolist()):
            for i_b, b_val in enumerate(betas_t.tolist()):
                for i_f, f_val in enumerate(fields_t.tolist()):
                    gk = estimate_green_kubo(
                        beta=float(b_val), field=float(f_val), delta=float(d_val),
                        device=device, seed=seed + idx, **gk_cfg,
                    )
                    idx += 1
                    l_mat = gk["L"].double()
                    l_sym = 0.5 * (l_mat + l_mat.T)
                    if abs(float(f_val)) < 1e-12:
                        l_sym[0, 1] = 0.0
                        l_sym[1, 0] = 0.0
                    evals, evecs = torch.linalg.eigh(l_sym)
                    l_psd = evecs @ torch.diag(torch.clamp(evals, min=1e-4)) @ evecs.T
                    d_table[i_d, i_b, i_f] = l_psd @ torch.linalg.inv(gk["chi"].double())

        return {
            "deltas": deltas_t.float().cpu(),
            "betas": betas_t.float().cpu(),
            "fields": fields_t.float().cpu(),
            "d_table": d_table.float().cpu(),
            "thermo_betas": thermo_betas.float().cpu(),
            "thermo_fields": thermo_fields.float().cpu(),
            "mz_mesh": torch.stack(mz_meshes, dim=0).float().cpu(),
            "e_mesh": torch.stack(e_meshes, dim=0).float().cpu(),
            "dmz_db": torch.stack(dmz_dbs, dim=0).float().cpu(),
            "dmz_df": torch.stack(dmz_dfs, dim=0).float().cpu(),
            "de_db": torch.stack(de_dbs, dim=0).float().cpu(),
            "de_df": torch.stack(de_dfs, dim=0).float().cpu(),
        }

    def _invert_blended_delta(
        self,
        il: torch.Tensor,
        ih: torch.Tensor,
        w_d: torch.Tensor,
        mz_abs: torch.Tensor,
        e_val: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tb = self.thermo_betas.double()
        tf = self.thermo_fields.double()
        b_min, b_max = float(tb[0].item()), float(tb[-1].item())
        f_min, f_max = float(tf[0].item()), float(tf[-1].item())
        n_f = tf.shape[0]
        batch_size = il.shape[0]
        w_ = w_d[:, None, None]

        mz_g = (1.0 - w_) * self.mz_mesh[il].double() + w_ * self.mz_mesh[ih].double()
        e_g = (1.0 - w_) * self.e_mesh[il].double() + w_ * self.e_mesh[ih].double()
        dmz_db = (1.0 - w_) * self.dmz_db[il].double() + w_ * self.dmz_db[ih].double()
        dmz_df = (1.0 - w_) * self.dmz_df[il].double() + w_ * self.dmz_df[ih].double()
        de_db = (1.0 - w_) * self.de_db[il].double() + w_ * self.de_db[ih].double()
        de_df = (1.0 - w_) * self.de_df[il].double() + w_ * self.de_df[ih].double()

        dist2 = (mz_abs[:, :, None] - mz_g.reshape(batch_size, -1)[:, None, :]) ** 2 + (
            e_val[:, :, None] - e_g.reshape(batch_size, -1)[:, None, :]
        ) ** 2
        nn_idx = dist2.argmin(dim=-1)
        b_hat = tb[nn_idx // n_f]
        f_hat = tf[nn_idx % n_f]

        for _ in range(4):
            dm = mz_abs - _interp_2d_regular(mz_g, b_hat, f_hat, b_min, b_max, f_min, f_max)
            de = e_val - _interp_2d_regular(e_g, b_hat, f_hat, b_min, b_max, f_min, f_max)
            j00 = _interp_2d_regular(dmz_db, b_hat, f_hat, b_min, b_max, f_min, f_max)
            j01 = _interp_2d_regular(dmz_df, b_hat, f_hat, b_min, b_max, f_min, f_max)
            j10 = _interp_2d_regular(de_db, b_hat, f_hat, b_min, b_max, f_min, f_max)
            j11 = _interp_2d_regular(de_df, b_hat, f_hat, b_min, b_max, f_min, f_max)
            det = j00 * j11 - j01 * j10
            det_sign = torch.where(det >= 0.0, 1.0, -1.0)
            sdet = torch.where(det.abs() > 1e-10, det, det_sign * 1e-10)
            db_step = torch.clamp((j11 * dm - j01 * de) / sdet, -0.5, 0.5)
            df_step = torch.clamp((-j10 * dm + j00 * de) / sdet, -0.5, 0.5)
            b_hat = torch.clamp(b_hat + db_step, b_min, b_max)
            f_hat = torch.clamp(f_hat + df_step, f_min, f_max)

        return b_hat, f_hat

    def predict_diffusivity(
        self,
        u_face: torch.Tensor,
        delta: torch.Tensor | float,
        dt: float | None = None,
        dx: float | None = None,
    ) -> torch.Tensor:
        """Predict local Green-Kubo 2x2 diffusivity D^{GK}(u_{i+1/2}, delta) of shape (B, 2, 2, Nx)."""
        if u_face.ndim == 4:
            u_face = u_face[:, -1]
        out_dtype = u_face.dtype
        batch_size, _, _ = u_face.shape
        if not isinstance(delta, torch.Tensor):
            delta_t = torch.full((batch_size,), float(delta), device=u_face.device, dtype=torch.float64)
        elif delta.ndim == 0:
            delta_t = delta.expand(batch_size).to(device=u_face.device, dtype=torch.float64)
        else:
            delta_t = delta.to(device=u_face.device, dtype=torch.float64)

        deltas_64 = self.deltas.double()
        betas_64 = self.betas.double()
        fields_64 = self.fields.double()
        d_tab_64 = self.d_table.double()

        mz = u_face[:, 0].double()
        e_val = u_face[:, 1].double()
        mz_abs = mz.abs()

        dc = torch.clamp(delta_t, deltas_64[0], deltas_64[-1])
        idx_low = torch.clamp(torch.searchsorted(deltas_64, dc, right=True) - 1, 0, deltas_64.shape[0] - 2)
        idx_high = idx_low + 1
        w_d = (dc - deltas_64[idx_low]) / torch.clamp(deltas_64[idx_high] - deltas_64[idx_low], min=1e-12)

        b_hat, f_hat = self._invert_blended_delta(idx_low, idx_high, w_d, mz_abs, e_val)
        dl = _interp_2d_nonuniform(d_tab_64[idx_low], b_hat, f_hat, betas_64, fields_64)
        dh = _interp_2d_nonuniform(d_tab_64[idx_high], b_hat, f_hat, betas_64, fields_64)

        w_d_ = w_d[:, None, None, None]
        d_out = (1.0 - w_d_) * dl + w_d_ * dh

        d_mat = d_out.permute(0, 2, 3, 1).contiguous()
        sgn = torch.where(mz < 0.0, -1.0, 1.0)
        d_mat[:, 0, 1] = d_mat[:, 0, 1] * sgn
        d_mat[:, 1, 0] = d_mat[:, 1, 0] * sgn

        dt_val = self.dt_macro if dt is None else float(dt)
        dx_val = self.dx_macro if dx is None else float(dx)
        cfl_limit = 0.45 * (dx_val ** 2) / (dt_val / self.substeps)
        m_half = 0.5 * (d_mat[:, 0, 0] + d_mat[:, 1, 1])
        delta_d = 0.5 * (d_mat[:, 0, 0] - d_mat[:, 1, 1])
        disc = delta_d * delta_d + d_mat[:, 0, 1] * d_mat[:, 1, 0]
        eig_bound = m_half.abs() + torch.sqrt(disc.abs() + 1e-12)
        cap = torch.clamp(0.99 * cfl_limit / torch.clamp(eig_bound, min=1e-12), max=1.0)
        d_mat = d_mat * cap[:, None, None, :]
        return d_mat.to(dtype=out_dtype)

    def predict_flux(
        self,
        history: torch.Tensor,
        delta: torch.Tensor | float,
        dt: float | None = None,
        dx: float | None = None,
    ) -> torch.Tensor:
        u_curr = history[:, -1] if history.ndim == 4 else history
        dx_val = self.dx_macro if dx is None else float(dx)
        u_next = torch.roll(u_curr, shifts=-1, dims=-1)
        u_face = 0.5 * (u_curr + u_next)
        du_dx = (u_next - u_curr) / dx_val
        d_mat = self.predict_diffusivity(u_face, delta, dt=dt, dx=dx_val)
        return -torch.einsum("badx,bdx->bax", d_mat, du_dx)

    def forward(
        self,
        history_or_u: torch.Tensor,
        delta: torch.Tensor | float,
        dt: float | None = None,
        dx: float | None = None,
        return_flux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        cur = history_or_u[:, -1] if history_or_u.ndim == 4 else history_or_u
        dt_val = self.dt_macro if dt is None else float(dt)
        dx_val = self.dx_macro if dx is None else float(dx)
        dt_sub = dt_val / self.substeps
        flux_acc = None
        for _ in range(self.substeps):
            flux = self.predict_flux(cur, delta, dt=dt_val, dx=dx_val)
            flux_acc = flux if flux_acc is None else (flux_acc + flux)
            cur = cur - dt_sub * (flux - torch.roll(flux, shifts=1, dims=-1)) / dx_val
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
        cur = history[:, -1]
        preds, fluxes = [], []
        for _ in range(steps):
            cur, flux = self.forward(cur, delta_t, dt=dt, dx=dx, return_flux=True)
            preds.append(cur)
            fluxes.append(flux)
        pred_traj = torch.stack(preds, dim=1)
        return (pred_traj, torch.stack(fluxes, dim=1)) if return_fluxes else pred_traj


def build_model(model_type: str, **kwargs) -> nn.Module:
    kind = model_type.lower().strip()
    if kind == "flux":
        return FluxFormFNO1D(**kwargs)
    if kind == "stencil":
        return FluxFormStencilCNN1D(**kwargs)
    if kind == "unconstrained":
        return UnconstrainedFNO1D(project_mean=False, **kwargs)
    if kind == "projected":
        return UnconstrainedFNO1D(project_mean=True, **kwargs)
    if kind == "local":
        return LocalConstitutiveNet(**kwargs)
    raise ValueError(
        f"Unknown model_type '{model_type}'. Choose 'flux', 'stencil', 'unconstrained', 'projected', or 'local'."
    )
