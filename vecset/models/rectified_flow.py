"""Rectified Flow model for latent generation.

Rectified Flow (Liu et al., 2022 "Flow Straight and Fast"):
  - Linear interpolation: x_t = (1 - t) * noise + t * data
  - Velocity target:      v = data - noise
  - Network learns:       v_theta(x_t, t) ≈ v
  - Sampling: ODE from t=0 (noise) to t=1 (data) via Euler steps
"""

import math
import torch
import torch.nn as nn


class SinusoidalTimeEmbed(nn.Module):
    """Sinusoidal positional embedding for scalar timestep."""
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        args = t[:, None] * freqs[None, :]
        return torch.cat([args.sin(), args.cos()], dim=-1)


class VelocityMLP(nn.Module):
    """Time-conditioned MLP that predicts velocity v(x_t, t).

    Architecture:
        time → SinusoidalTimeEmbed → linear → time_emb
        [x_t; time_emb] → MLP with residual blocks → v
    """
    def __init__(self, latent_dim: int = 256, hidden_dim: int = 1024,
                 n_layers: int = 6, time_dim: int = 256, dropout: float = 0.0):
        super().__init__()
        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbed(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        self.input_proj = nn.Linear(latent_dim + time_dim, hidden_dim)

        blocks = []
        for _ in range(n_layers):
            blocks.append(ResBlock(hidden_dim, dropout))
        self.blocks = nn.ModuleList(blocks)

        self.output_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: noisy latent [B, latent_dim]
            t: timestep [B] in [0, 1]
        Returns:
            v: predicted velocity [B, latent_dim]
        """
        t_emb = self.time_embed(t)                       # [B, time_dim]
        h = self.input_proj(torch.cat([x, t_emb], dim=-1))  # [B, hidden_dim]
        for block in self.blocks:
            h = block(h)
        return self.output_proj(h)                        # [B, latent_dim]


class ResBlock(nn.Module):
    """Pre-norm residual block: LayerNorm → Linear → SiLU → Dropout → Linear → residual."""
    def __init__(self, dim: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class RectifiedFlow(nn.Module):
    """Rectified Flow wrapper: training loss + ODE sampling."""

    def __init__(self, latent_dim: int = 256, hidden_dim: int = 1024,
                 n_layers: int = 6, time_dim: int = 256, dropout: float = 0.0,
                 logit_normal: bool = True):
        super().__init__()
        self.latent_dim = latent_dim
        self.logit_normal = logit_normal
        self.velocity_net = VelocityMLP(
            latent_dim=latent_dim, hidden_dim=hidden_dim,
            n_layers=n_layers, time_dim=time_dim, dropout=dropout,
        )

        # Zero-init final output layer for training stability
        nn.init.zeros_(self.velocity_net.output_proj[-1].weight)
        nn.init.zeros_(self.velocity_net.output_proj[-1].bias)

    def forward(self, data: torch.Tensor) -> dict:
        """Training forward: compute rectified flow loss.

        Args:
            data: clean latents [B, latent_dim]
        Returns:
            dict with 'loss' (scalar) and diagnostics
        """
        B = data.shape[0]
        device = data.device

        # Sample random timestep and noise
        if self.logit_normal:
            t = torch.sigmoid(torch.randn(B, device=device))
        else:
            t = torch.rand(B, device=device)
        noise = torch.randn_like(data)

        # Linear interpolation: x_t = (1-t)*noise + t*data
        x_t = (1 - t[:, None]) * noise + t[:, None] * data

        # Target velocity: v = data - noise
        v_target = data - noise

        # Predict velocity
        v_pred = self.velocity_net(x_t, t)

        # MSE loss
        loss = (v_pred - v_target).pow(2).mean()

        return {
            'loss': loss,
            'v_norm': v_pred.detach().norm(dim=-1).mean(),
        }

    @torch.no_grad()
    def sample(self, n_samples: int, n_steps: int = 100,
               device: torch.device = None) -> torch.Tensor:
        """Generate samples via Euler ODE integration from t=0 to t=1.

        Args:
            n_samples: number of samples to generate
            n_steps: number of Euler steps (more = better quality)
            device: device for generation
        Returns:
            samples: [n_samples, latent_dim]
        """
        dt = 1.0 / n_steps
        x = torch.randn(n_samples, self.latent_dim, device=device)

        for i in range(n_steps):
            t = torch.full((n_samples,), i * dt, device=device)
            v = self.velocity_net(x, t)
            x = x + v * dt

        return x

    @torch.no_grad()
    def sample_midpoint(self, n_samples: int, n_steps: int = 50,
                        device: torch.device = None) -> torch.Tensor:
        """Generate samples via midpoint method (2nd-order, better than Euler).

        Args:
            n_samples: number of samples to generate
            n_steps: number of steps
            device: device for generation
        Returns:
            samples: [n_samples, latent_dim]
        """
        dt = 1.0 / n_steps
        x = torch.randn(n_samples, self.latent_dim, device=device)

        for i in range(n_steps):
            t = torch.full((n_samples,), i * dt, device=device)
            t_mid = torch.full((n_samples,), (i + 0.5) * dt, device=device)

            v = self.velocity_net(x, t)
            x_mid = x + v * (dt / 2)
            v_mid = self.velocity_net(x_mid, t_mid)
            x = x + v_mid * dt

        return x
