"""Media efficiency: ToMe patch routing, DeepCache/TeaCache,
RoPE-scaling camera control, REPA loss, aspect bucketing,
direct-to-disk streaming.  Gains are design targets, unmeasured."""
from __future__ import annotations

import math
import os

import numpy as np


def tome_merge(tokens, merge_ratio: float = 0.4):
    """Merge most-similar latent tokens (static background).
    tokens (N,D) -> (merged, restore_index, counts)."""
    x = np.asarray(tokens, dtype=np.float64)
    n = len(x)
    keep = max(1, int(n * (1 - merge_ratio)))
    # greedy: sort by norm similarity to mean, merge tail into head
    order = np.argsort(np.linalg.norm(x - x.mean(0), axis=1))
    merged = x[order[:keep]].copy()
    counts = np.ones(keep)
    restore = np.empty(n, dtype=int)
    restore[order[:keep]] = np.arange(keep)
    for idx in order[keep:]:
        nearest = int(np.argmax(merged @ x[idx]))
        merged[nearest] = (merged[nearest] * counts[nearest]
                           + x[idx]) / (counts[nearest] + 1)
        counts[nearest] += 1
        restore[idx] = nearest
    return merged, restore, counts


def tome_unmerge(merged, restore):
    return np.asarray(merged)[np.asarray(restore)]


class FeatureCache:
    """DeepCache/TeaCache: reuse middle-block activations across
    adjacent denoising steps when input change is small."""
    def __init__(self, threshold: float = 0.05, max_reuse: int = 2):
        self.threshold, self.max_reuse = threshold, max_reuse
        self.cached = None
        self.last_input = None
        self.reuse_count = 0
        self.hits = 0

    def get_or_compute(self, x, compute_fn):
        x = np.asarray(x, dtype=np.float64)
        if (self.cached is not None and self.reuse_count < self.max_reuse
                and np.mean(np.abs(x - self.last_input)) < self.threshold):
            self.reuse_count += 1
            self.hits += 1
            return self.cached, True
        self.cached = compute_fn(x)
        self.last_input = x.copy()
        self.reuse_count = 0
        return self.cached, False


def rope_camera_scale(positions, pan: float = 0.0, zoom: float = 1.0,
                      tilt: float = 0.0, base_freq: float = 10000.0):
    """Zero-extra-param motion/camera via RoPE frequency scaling +
    affine position shifts (pan/zoom/tilt vectors)."""
    pos = np.asarray(positions, dtype=np.float64) * zoom
    shift = np.zeros(pos.shape[-1]); shift[0] = pan
    if pos.shape[-1] > 1: shift[1] = tilt
    pos = pos + shift
    dims = pos.shape[-1]
    freqs = 1.0 / (base_freq ** (np.arange(0, dims, 2) / dims))
    angles = pos[..., :len(freqs)] * freqs
    return np.concatenate([np.cos(angles), np.sin(angles)], axis=-1)


def repa_loss(hidden, chimera_patch_embeds):
    """Align denoiser hidden states to Chimera vision-patch embeds
    (cosine alignment, training only)."""
    h = np.asarray(hidden, dtype=np.float64)
    t = np.asarray(chimera_patch_embeds, dtype=np.float64)
    n = min(len(h), len(t))
    h, t = h[:n], t[:n]
    cos = np.sum(h * t, axis=1) / (
        np.linalg.norm(h, axis=1) * np.linalg.norm(t, axis=1) + 1e-8)
    return float(1.0 - np.mean(cos))


ASPECT_BUCKETS = {"1:1": (512, 512), "16:9": (512, 288),
                  "9:16": (288, 512), "4:3": (512, 384)}


def aspect_bucket(width: int, height: int,
                  progressive_stage: int = 2) -> tuple[int, int, str]:
    """Progressive multi-resolution: stage1 256, stage2 512 buckets."""
    ratio = width / max(1, height)
    name = min(ASPECT_BUCKETS,
               key=lambda k: abs(ASPECT_BUCKETS[k][0]
                                 / ASPECT_BUCKETS[k][1] - ratio))
    w, h = ASPECT_BUCKETS[name]
    if progressive_stage == 1:
        w, h = w // 2, h // 2
    return w, h, name


class DiskFrameStreamer:
    """Direct-to-disk streaming: frames written as they decode,
    never accumulated in RAM (raw .npy frames + manifest)."""
    def __init__(self, directory: str):
        self.directory = directory
        os.makedirs(directory, exist_ok=True)
        self.count = 0

    def write_frame(self, frame) -> str:
        path = os.path.join(self.directory,
                            f"frame_{self.count:05d}.npy")
        np.save(path, np.asarray(frame))
        self.count += 1
        return path

    def write_mp4(self, frames, fps: int = 24) -> str:
        """Encode frames to mp4 via ffmpeg pipe if available."""
        import shutil, subprocess
        frames = [np.asarray(f) for f in frames]
        path = os.path.join(self.directory, "render.mp4")
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            try:
                import imageio_ffmpeg
                ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
            except Exception:
                ffmpeg = None
        if not ffmpeg or not frames:
            for f in frames:
                self.write_frame(f)
            return self.finish()["manifest"]
        h, w = frames[0].shape[-2], frames[0].shape[-1]
        proc = subprocess.Popen(
            [ffmpeg, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
             "-pix_fmt", "yuv420p", path],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL)
        for f in frames:
            arr = np.clip(f, 0, 1)
            if arr.shape[0] == 3:
                arr = np.moveaxis(arr, 0, -1)
            proc.stdin.write((arr * 255).astype(np.uint8).tobytes())
        proc.stdin.close(); proc.wait()
        return path

    def finish(self) -> dict:
        manifest = os.path.join(self.directory, "manifest.txt")
        with open(manifest, "w") as fh:
            fh.write(f"frames={self.count}\n")
        return {"frames": self.count, "directory": self.directory,
                "manifest": manifest}


__all__ = ["tome_merge", "tome_unmerge", "FeatureCache",
           "rope_camera_scale", "repa_loss", "aspect_bucket",
           "DiskFrameStreamer", "ASPECT_BUCKETS"]
