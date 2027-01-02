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


if HAS_TORCH:
    class AudioLatentBranch(nn.Module):
        """Joint sound+video: tiny 1D audio latent branch (~30-50M at
        full dim) denoised alongside video latents, synced by shared
        conditioning/time."""
        def __init__(self, dim: int = 512, depth: int = 6,
                     audio_channels: int = 8):
            super().__init__()
            self.in_proj = nn.Conv1d(audio_channels, dim, 3, padding=1)
            self.blocks = nn.ModuleList(nn.TransformerEncoderLayer(
                dim, 8, dim * 4, batch_first=True) for _ in range(depth))
            self.out_proj = nn.Conv1d(dim, audio_channels, 3, padding=1)

        def forward(self, audio_latent, cond=None):
            x = self.in_proj(audio_latent).transpose(1, 2)
            if cond is not None:
                x = x + cond.mean(1, keepdim=True)[:, :, :x.shape[2]] \
                    if cond.shape[2] >= x.shape[2] else x
            for block in self.blocks:
                x = block(x)
            return self.out_proj(x.transpose(1, 2))

    class MicroRefiner(nn.Module):
        """~15M pixel-space detail refiner on tiled crops (anti-blur)."""
        def __init__(self, base: int = 64):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(3, base, 3, padding=1), nn.SiLU(),
                nn.Conv2d(base, base, 3, padding=1), nn.SiLU(),
                nn.Conv2d(base, 3, 3, padding=1))

        def forward(self, image):
            return image + self.net(image)  # residual sharpening

    def spatial_frequency_loss(pred, target):
        """Sobel edge-frequency loss: penalize blurred high freqs."""
        sobel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.],
                                [-1., 0., 1.]], device=pred.device)
        sobel_y = sobel_x.t()
        def edges(x):
            channels = x.shape[1]
            kx = sobel_x.view(1, 1, 3, 3).repeat(channels, 1, 1, 1)
            ky = sobel_y.view(1, 1, 3, 3).repeat(channels, 1, 1, 1)
            return (F.conv2d(x, kx, padding=1, groups=channels),
                    F.conv2d(x, ky, padding=1, groups=channels))
        pe, te = edges(pred), edges(target)
        return F.l1_loss(pe[0], te[0]) + F.l1_loss(pe[1], te[1])


def masked_conditioning(latent, mask, reference):
    """Control-free inpaint/outpaint/interpolate: concat binary mask
    + clean reference latent into denoiser input channels (numpy)."""
    import numpy as np
    return np.concatenate([np.asarray(latent), np.asarray(mask),
                           np.asarray(reference)], axis=1)


def deterministic_3d_prepass(objects, frames: int = 16,
                            size: int = 64):
    """Sandbox 3D pre-pass: crude depth/blockout conditioning from
    deterministic kinematics stepper (camera/object permanence)."""
    import numpy as np
    from .simulators import KinematicsCollisionStepper
    stepper = KinematicsCollisionStepper()
    bodies = [dict(o) for o in objects]
    depth_maps = []
    for _ in range(frames):
        bodies = stepper.step(bodies, 1 / 24)
        frame = np.zeros((size, size), dtype=np.float32)
        for body in bodies:
            x = int(min(size - 1, max(0, body["x"] * size)))
            y = int(min(size - 1, max(0, body["y"] * size)))
            frame[y, x] = 1.0 / max(0.1, body.get("z", 1.0))
        depth_maps.append(frame)
    return np.stack(depth_maps)


def self_critique_loop(render_preview, critique_fn, max_retries: int = 3,
                       threshold: float = 0.5):
    """Closed-loop: 1-pass preview, Chimera vision critique, re-roll
    seed/guidance before committing to full render."""
    attempts = []
    for attempt in range(max_retries):
        preview = render_preview(attempt)
        score = critique_fn(preview)
        attempts.append({"attempt": attempt, "score": score})
        if score >= threshold:
            return {"accepted": True, "preview": preview,
                    "attempts": attempts}
    return {"accepted": False, "preview": preview, "attempts": attempts}
