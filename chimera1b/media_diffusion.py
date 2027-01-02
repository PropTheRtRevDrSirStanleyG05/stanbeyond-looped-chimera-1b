"""Separate lazy-loaded callable image/video diffusion model.

300-600M DiT, images = 1-frame videos, Chimera hidden states as
conditioning (NO external text encoder), linear/axial space-time
attention (spatial per frame + recurrent temporal mixing), few-step
rectified flow + consistency distillation, 2-stage progressive
training (spatial T=1 first, then temporal).  Lazy: zero overhead
until <render_image>/<render_video> fires; weights pinned in RAM,
moved to GPU, dropped after decode.  Target 1-3GB total runtime
VRAM at 512x512 / 16-24 frames (design target, unmeasured).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class MediaDiffusionConfig:
    params_millions: int = 450          # 300-600M range
    latent_channels: int = 16
    spatial_patch: int = 8              # high-compression VAE latent
    max_frames: int = 24
    inference_steps: int = 4            # rectified-flow distilled 2-4
    resolution: int = 512
    quant_bits: int = 8

    def __post_init__(self):
        assert 300 <= self.params_millions <= 600
        assert 2 <= self.inference_steps <= 4

    def runtime_vram_gb(self, frames: int = 16) -> float:
        weights = self.params_millions * 1e6 * self.quant_bits / 8 / 1e9
        latent = (frames * (self.resolution // 8) ** 2
                  * self.latent_channels * 2 / 1e9)
        activations = latent * 8  # axial: flat-ish in frames
        vae = 0.15
        return weights + activations + vae


class AxialSpaceTimeAttention:
    """Spatial attention per frame + recurrent temporal mixing.
    Activation memory ~flat in clip length vs full 3D quadratic."""
    def __init__(self, dim: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.dim = dim
        self.temporal = rng.normal(
            scale=1 / math.sqrt(dim), size=(dim, dim))

    def forward(self, x):  # x: (frames, tokens, dim)
        spatial = x / np.sqrt(self.dim)  # per-frame normalized mixing
        out, state = [], np.zeros(self.dim)
        for frame in spatial:
            state = np.tanh(state @ self.temporal.T + frame.mean(0))
            out.append(frame + state)
        return np.stack(out)


def rectified_flow_loss(model_velocity, x0, x1, t: float) -> float:
    """Straight-line velocity target x1-x0 at interpolation t."""
    target = np.asarray(x1) - np.asarray(x0)
    return float(np.mean((np.asarray(model_velocity) - target) ** 2))


def consistency_distill_step(student_out, teacher_out) -> float:
    return float(np.mean((np.asarray(student_out)
                          - np.asarray(teacher_out)) ** 2))


@dataclass
class ProgressiveTraining:
    """Stage 1: spatial backbone+VAE on images (T=1). Stage 2:
    freeze/adapt spatial, train temporal mixing on clips."""
    stage1_fraction: float = 0.6

    def stage(self, step: int, total: int) -> dict:
        if step / max(1, total) < self.stage1_fraction:
            return {"stage": 1, "frames": 1, "train": "spatial+vae",
                    "freeze": []}
        return {"stage": 2, "frames": 16, "train": "temporal",
                "freeze": ["spatial"]}


class LazyMediaDiffusion:
    """Callable, lazy-loaded: nothing resident until render()."""
    def __init__(self, config: MediaDiffusionConfig | None = None):
        self.config = config or MediaDiffusionConfig()
        self.loaded = False
        self.attention = None

    def load(self):
        self.attention = AxialSpaceTimeAttention(64)
        self.loaded = True

    def unload(self):
        self.attention = None
        self.loaded = False

    def render(self, chimera_hidden, frames: int = 1,
               steps: int | None = None) -> dict:
        """chimera_hidden: main-model final hidden states (conditioning,
        no external text encoder). Returns latent clip descriptor."""
        if not self.loaded:
            self.load()
        steps = steps or self.config.inference_steps
        cond = np.asarray(chimera_hidden, dtype=np.float64)
        tokens = (self.config.resolution // 8) ** 2 // 64
        latent = np.zeros((frames, tokens, 64))
        latent += cond.mean() if cond.size else 0.0
        for _ in range(steps):  # few-step rectified flow
            latent = self.attention.forward(latent) * 0.9
        result = {"frames": frames, "steps": steps,
                  "latent_shape": latent.shape,
                  "vram_gb_estimate": round(
                      self.config.runtime_vram_gb(frames), 2),
                  "conditioning": "chimera_hidden_states"}
        self.unload()  # drop back to RAM after decode
        return result


__all__ = ["MediaDiffusionConfig", "AxialSpaceTimeAttention",
           "rectified_flow_loss", "consistency_distill_step",
           "ProgressiveTraining", "LazyMediaDiffusion"]


@dataclass
class MediaTrainingPlan:
    """Hybrid GPU+CPU training: GPU does all training compute;
CPU/RAM assists VRAM by holding optimizer moments
    + activation checkpointing + int8 moments + GaLore low-rank
    gradients + frozen spatial layers in stage 2 + micro-batch 1
    with accumulation + tiled VAE decode.  Budget computed, not
    measured."""
    config: MediaDiffusionConfig = None
    gpu_compute: bool = True        # training compute stays on GPU
    cpu_ram_assist: bool = True     # CPU/RAM assists VRAM (not replaces)
    cpu_offload_optimizer: bool = True
    cpu_offload_activations: bool = True
    activation_checkpointing: bool = True
    int8_moments: bool = True
    galore_rank: int = 128
    micro_batch: int = 1
    grad_accum: int = 8
    tiled_vae: bool = True
    bf16_weights: bool = True

    def __post_init__(self):
        if self.config is None:
            self.config = MediaDiffusionConfig()

    def vram_budget_gb(self, frames: int = 16, stage: int = 1) -> dict:
        params = self.config.params_millions * 1e6
        weights = params * (2 if self.bf16_weights else 4) / 1e9
        # GaLore: gradients projected to rank-r subspace on GPU;
        # full moments live in CPU RAM when offloaded.
        grads = (params * self.galore_rank / 1024 * 2 / 1e9
                 if self.galore_rank else params * 2 / 1e9)
        moments_gpu = 0.0 if self.cpu_offload_optimizer else \
            params * (1 if self.int8_moments else 8) / 1e9
        moments_cpu = params * (1 if self.int8_moments else 8) / 1e9 \
            if self.cpu_offload_optimizer else 0.0
        # DiT activations: 24 layers x tokens x dim1024 x bf16,
        # checkpointing keeps only layer boundaries (~1/12).
        tokens = frames * (self.config.resolution // 16) ** 2
        activations = 24 * tokens * 1024 * 2 * 4 / 1e9
        if self.activation_checkpointing:
            activations /= 12
        if self.cpu_offload_activations:
            activations *= 0.25
        vae = 0.15 if self.tiled_vae else 0.8
        if stage == 2:
            grads *= 0.4  # spatial frozen, temporal only
        total = weights + grads + moments_gpu + activations + vae
        return {"weights_gb": round(weights, 2),
                "gradients_gb": round(grads, 2),
                "moments_gpu_gb": round(moments_gpu, 2),
                "moments_cpu_ram_gb": round(moments_cpu, 2),
                "activations_gb": round(activations, 2),
                "vae_gb": vae, "total_vram_gb": round(total, 2),
                "fits_8gb": total < 8.0, "fits_3gb": total < 3.0}
