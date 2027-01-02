"""Torch MediaDiT + 3D causal VAE with real (untrained) weights.

Separate lazy callable; conditioning = Chimera hidden states
projected in (no external text encoder).  Axial space-time:
spatial attention per frame + recurrent temporal mixing.
Rectified-flow training objective; few-step inference.
Weights are randomly initialized architecture -- training is
Stanley's, on his hardware.
"""
from __future__ import annotations

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False


if HAS_TORCH:
    class CausalVAE(nn.Module):
        """3D causal spatiotemporal VAE: (B,3,T,H,W)->latent /8 spatial."""
        def __init__(self, latent_channels: int = 16, base: int = 64):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Conv3d(3, base, 3, padding=1), nn.SiLU(),
                nn.Conv3d(base, base * 2, 4, stride=(1, 2, 2), padding=1),
                nn.SiLU(),
                nn.Conv3d(base * 2, base * 4, 4, stride=(1, 2, 2),
                          padding=1), nn.SiLU(),
                nn.Conv3d(base * 4, latent_channels * 2, 3, padding=1))
            self.decoder = nn.Sequential(
                nn.Conv3d(latent_channels, base * 4, 3, padding=1),
                nn.SiLU(),
                nn.ConvTranspose3d(base * 4, base * 2, 4,
                                   stride=(1, 2, 2), padding=1), nn.SiLU(),
                nn.ConvTranspose3d(base * 2, base, 4, stride=(1, 2, 2),
                                   padding=1), nn.SiLU(),
                nn.Conv3d(base, 3, 3, padding=1), nn.Tanh())

        def encode(self, x):
            mean, logvar = self.encoder(x).chunk(2, dim=1)
            return mean, logvar

        def decode(self, latent):
            return self.decoder(latent)

    class AxialBlock(nn.Module):
        def __init__(self, dim: int, heads: int = 8, cond_dim: int = 1536):
            super().__init__()
            self.spatial = nn.MultiheadAttention(dim, heads,
                                                 batch_first=True)
            self.temporal_cell = nn.GRUCell(dim, dim)
            self.cond_proj = nn.Linear(cond_dim, dim)
            self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
            self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.SiLU(),
                                     nn.Linear(dim * 4, dim))

        def forward(self, x, cond):
            # x: (B, T, N, D) frames x tokens; cond: Chimera hidden
            B, T, N, D = x.shape
            flat = x.reshape(B * T, N, D)
            attn, _ = self.spatial(self.norm1(flat), self.norm1(flat),
                                   self.norm1(flat))
            x = x + attn.reshape(B, T, N, D)
            state = self.cond_proj(cond).mean(1) if cond.dim() == 3 \
                else self.cond_proj(cond)
            frames = []
            for t in range(T):
                state = self.temporal_cell(x[:, t].mean(1), state)
                frames.append(x[:, t] + state.unsqueeze(1))
            x = torch.stack(frames, dim=1)
            return x + self.mlp(self.norm2(x))

    class MediaDiT(nn.Module):
        def __init__(self, dim: int = 1024, depth: int = 24,
                     latent_channels: int = 16, cond_dim: int = 1536,
                     patch: int = 2):
            super().__init__()
            self.dim, self.patch = dim, patch
            self.vae = CausalVAE(latent_channels)
            self.patch_in = nn.Conv3d(
                latent_channels, dim, (1, patch, patch),
                stride=(1, patch, patch))
            self.time_embed = nn.Sequential(nn.Linear(1, dim), nn.SiLU(),
                                            nn.Linear(dim, dim))
            self.blocks = nn.ModuleList(
                AxialBlock(dim, cond_dim=cond_dim) for _ in range(depth))
            self.out = nn.ConvTranspose3d(
                dim, latent_channels, (1, patch, patch),
                stride=(1, patch, patch))

        def forward(self, latent, t, chimera_hidden):
            # latent (B,C,T,H,W); t (B,); velocity prediction
            x = self.patch_in(latent)  # (B,D,T,H',W')
            B, D, T, H, W = x.shape
            x = x.permute(0, 2, 3, 4, 1).reshape(B, T, H * W, D)
            x = x + self.time_embed(t.float().view(B, 1)).view(B, 1, 1, D)
            for block in self.blocks:
                x = block(x, chimera_hidden)
            x = x.reshape(B, T, H, W, D).permute(0, 4, 1, 2, 3)
            return self.out(x)

        def rectified_flow_loss(self, latent_clean, chimera_hidden):
            noise = torch.randn_like(latent_clean)
            t = torch.rand(latent_clean.shape[0],
                           device=latent_clean.device)
            view = t.view(-1, 1, 1, 1, 1)
            interpolated = (1 - view) * noise + view * latent_clean
            velocity = self(interpolated, t, chimera_hidden)
            return F.mse_loss(velocity, latent_clean - noise)

        @torch.no_grad()
        def sample(self, chimera_hidden, frames: int = 16,
                   height: int = 64, width: int = 64, steps: int = 4,
                   latent_channels: int = 16):
            device = chimera_hidden.device
            latent = torch.randn(1, latent_channels, frames, height,
                                 width, device=device)
            for i in range(steps):
                t = torch.tensor([i / steps], device=device)
                latent = latent + self(latent, t, chimera_hidden) / steps
            return self.vae.decode(latent)

    def count_media_params(dim: int = 1024, depth: int = 24) -> int:
        model = MediaDiT(dim=dim, depth=depth)
        return sum(p.numel() for p in model.parameters())
else:  # pragma: no cover
    MediaDiT = CausalVAE = None

__all__ = ["MediaDiT", "CausalVAE", "HAS_TORCH"]
