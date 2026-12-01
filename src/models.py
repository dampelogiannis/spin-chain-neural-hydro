"""
1D fourier neuural operators for emergent spin-chain hydrodynamics:
  - FluxFormFNO1D: predicts staggered bond currents j_{i+1/2} = [j^z, j^E] and updates
    conserved densities u = [m^z, e] using exact finite-volume continuity eq.
  - UnconstrainedFNO1D: parameter-matched baseline predicting cell-centered du/dt directly.
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv1d(nn.Module):
    """
    1D periodic Fourier integral operator layer truncating at `modes` lowest wavenumbers.
    stores real and imaginary weights explicitly as real Parameters for clean float32/float64
    casting, exact parameter counting, and optimizer compatibility.
    """

    def __init__(self, in_channels: int, out_channels: int, modes: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes

        scale = 1.0 / math.sqrt(in_channels * out_channels)
        self.weight_real = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes))
        self.weight_imag = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (B, C_in, Nx)
        Returns:
            Tensor of shape (B, C_out, Nx)
        """
        batch_size, _, nx = x.shape
        x_ft = torch.fft.rfft(x, dim=-1)  # (B, C_in, Nx // 2 + 1)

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
    """
    Translation-equivariant FNO layer with multiplicative FiLM conditioning on anisotropy delta:
        h_next = x + GELU( (1 + gamma(delta)) * (SpectralConv(x) + W_1x1(x)) + beta(delta) )
    """

    def __init__(self, width: int, modes: int, cond_dim: int) -> None:
        super().__init__()
        self.spectral = SpectralConv1d(width, width, modes)
        self.pointwise = nn.Conv1d(width, width, kernel_size=1)
        self.film = nn.Linear(cond_dim, 2 * width)
        # Small near-identity FiLM initialization preserves early stability and step-1 gradients
        nn.init.normal_(self.film.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.film.bias)

    def forward(self, x: torch.Tensor, cond_emb: torch.Tensor) -> torch.Tensor:
        h = self.spectral(x) + self.pointwise(x)
        gamma, beta = self.film(cond_emb).chunk(2, dim=-1)  # each (B, width)
        h = (1.0 + gamma.unsqueeze(-1)) * h + beta.unsqueeze(-1)
        return x + F.gelu(h)


class _ConditionedFNOBackbone1D(nn.Module):
    """shared delta-conditioned 1D FNO trunk used identically by FluxForm and unconstrained models."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        modes: int = 12,
        width: int = 32,
        num_layers: int = 4,
    ) -> None:
        super().__init__()
        cond_dim = width
        self.delta_mlp = nn.Sequential(
            nn.Linear(1, cond_dim),
            nn.GELU(),
            nn.Linear(cond_dim, cond_dim),
            nn.GELU(),
        )
        # +1 input channel for normalized scalar delta broadcast across space
        self.lift = nn.Conv1d(in_channels + 1, width, kernel_size=1)
        self.blocks = nn.ModuleList(
            [_FNOBlock1D(width=width, modes=modes, cond_dim=cond_dim) for _ in range(num_layers)]
        )
        self.proj = nn.Sequential(
            nn.Conv1d(width, width, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(width, out_channels, kernel_size=1),
        )
        # Small output initialization keeps multi-step rollouts near identity at epoch 0
        nn.init.zeros_(self.proj[-1].bias)
        self.proj[-1].weight.data.mul_(0.01)

    def forward(self, features: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: (B, C_in, Nx)
            delta:    (B,) XXZ anisotropy in [0.5, 2.5]
        Returns:
            (B, C_out, Nx)
        """
        batch_size, _, nx = features.shape
        # Center delta around 1.5 (midpoint of [0.5, 2.5]) to [-1, 1]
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
    Conservative Flux-Form 1D Fourier Neural Operator.

    Maps a history window of cell-centered states [u(t - (M-1)dt), ..., u(t)] to staggered
    inter-cell currents j_{i+1/2} = [j^z_{i+1/2}, j^E_{i+1/2}] on bond (i, i+1), and advances
    u(t) via exact discrete finite-volume continuity:
        u_i(t + dt) = u_i(t) - (dt / dx) * (j_{i+1/2} - j_{i-1/2}).

    Guarantees exact spatial sum conservation of m^z and e, and makes every spatially
    homogeneous equilibrium state an exact fixed point by translation equivariance.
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

        # Per history frame: 2 bond-averaged densities + 2 bond finite-difference gradients = 4*M
        in_channels = 4 * history_steps
        self.backbone = _ConditionedFNOBackbone1D(
            in_channels=in_channels,
            out_channels=2,
            modes=modes,
            width=width,
            num_layers=num_layers,
        )

    def _build_staggered_bond_features(self, history: torch.Tensor, dx: float) -> torch.Tensor:
        """
        Construct features aligned directly on staggered faces x_{i+1/2} between cell i and i+1:
            u_face_{i+1/2}     = 0.5 * (u_i + u_{i+1})
            du_dx_face_{i+1/2} = (u_{i+1} - u_i) / dx
        """
        batch_size, m_steps, _, nx = history.shape
        u_next_cell = torch.roll(history, shifts=-1, dims=-1)
        u_face = 0.5 * (history + u_next_cell)
        du_dx_face = (u_next_cell - history) / dx

        stacked = torch.cat([u_face, du_dx_face], dim=2)  # (B, M, 4, Nx)
        return stacked.reshape(batch_size, m_steps * 4, nx)

    def predict_flux(
        self,
        history: torch.Tensor,
        delta: torch.Tensor | float,
        dx: float | None = None,
    ) -> torch.Tensor:
        """
        Predict inter-cell currents j_{i+1/2} = [j^z, j^E] of shape (B, 2, Nx),
        where spatial index i denotes bond (i, (i + 1) mod Nx).
        """
        history, delta_t = _prepare_inputs(history, delta, self.history_steps)
        dx_val = self.dx_macro if dx is None else float(dx)
        bond_features = self._build_staggered_bond_features(history, dx=dx_val)
        return self.backbone(bond_features, delta_t)

    def forward(
        self,
        history: torch.Tensor,
        delta: torch.Tensor | float,
        dt: float | None = None,
        dx: float | None = None,
    ) -> torch.Tensor:
        """Advance current state u(t) = history[:, -1] by one macroscopic step dt."""
        dt_val = self.dt_macro if dt is None else float(dt)
        dx_val = self.dx_macro if dx is None else float(dx)

        flux_right = self.predict_flux(history, delta, dx=dx_val)  # j_{i+1/2}
        flux_left = torch.roll(flux_right, shifts=1, dims=-1)     # j_{i-1/2}
        div_flux = (flux_right - flux_left) / dx_val

        u_curr = history[:, -1]
        return u_curr - dt_val * div_flux

    def rollout(
        self,
        history: torch.Tensor,
        delta: torch.Tensor | float,
        steps: int,
        dt: float | None = None,
        dx: float | None = None,
    ) -> torch.Tensor:
        """
        Autoregressively roll out `steps` future frames from initial `history` (B, M, 2, Nx).

        Returns:
            Predictions of shape (B, steps, 2, Nx).
        """
        history, delta_t = _prepare_inputs(history, delta, self.history_steps)
        buf = history
        preds = []
        for _ in range(steps):
            u_next = self.forward(buf, delta_t, dt=dt, dx=dx)
            preds.append(u_next)
            buf = torch.cat([buf[:, 1:], u_next.unsqueeze(1)], dim=1)
        return torch.stack(preds, dim=1)


class UnconstrainedFNO1D(nn.Module):
    """
    parameter-matched non-conservative baseline 1D FNO.

    receives cell-centered states and centered spatial derivatives (exact same 4*M input channels
    and FNO backbone capacity as FluxFormFNO1D), but predicts cell-centered time derivatives
    du/dt directly:
        u_i(t + dt) = u_i(t) + dt * f_theta(history, delta)_i
    without enforcing continuity or global conservation. --note to self: need to check this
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

        in_channels = 4 * history_steps
        self.backbone = _ConditionedFNOBackbone1D(
            in_channels=in_channels,
            out_channels=2,
            modes=modes,
            width=width,
            num_layers=num_layers,
        )

    def _build_cell_features(self, history: torch.Tensor, dx: float) -> torch.Tensor:
        batch_size, m_steps, _, nx = history.shape
        u_right = torch.roll(history, shifts=-1, dims=-1)
        u_left = torch.roll(history, shifts=1, dims=-1)
        du_dx_center = (u_right - u_left) / (2.0 * dx)

        stacked = torch.cat([history, du_dx_center], dim=2)  # (B, M, 4, Nx)
        return stacked.reshape(batch_size, m_steps * 4, nx)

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

        cell_features = self._build_cell_features(history, dx=dx_val)
        du_dt = self.backbone(cell_features, delta_t)
        return history[:, -1] + dt_val * du_dt

    def rollout(
        self,
        history: torch.Tensor,
        delta: torch.Tensor | float,
        steps: int,
        dt: float | None = None,
        dx: float | None = None,
    ) -> torch.Tensor:
        history, delta_t = _prepare_inputs(history, delta, self.history_steps)
        buf = history
        preds = []
        for _ in range(steps):
            u_next = self.forward(buf, delta_t, dt=dt, dx=dx)
            preds.append(u_next)
            buf = torch.cat([buf[:, 1:], u_next.unsqueeze(1)], dim=1)
        return torch.stack(preds, dim=1)


def build_model(model_type: str, **kwargs) -> FluxFormFNO1D | UnconstrainedFNO1D:
    """Factory helper for instantiating 'flux' or 'unconstrained' FNO models."""
    kind = model_type.lower().strip()
    if kind == "flux":
        return FluxFormFNO1D(**kwargs)
    if kind == "unconstrained":
        return UnconstrainedFNO1D(**kwargs)
    raise ValueError(f"Unknown model_type '{model_type}'. Choose 'flux' or 'unconstrained'.")