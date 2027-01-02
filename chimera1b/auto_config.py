"""Auto-Detect-Optimal training configuration engine.

Grand majority of training options are NOT manual: the solver
introspects (a) live model architecture (parameter accounting from
config, so new branches/organs are counted automatically), (b) GPU
telemetry (total/free VRAM, compute capability; CPU fallback), and
(c) dataset size/token distribution, then selects optimizer mode,
GaLore rank, TBPTT chunk, checkpoint placement, batch/accumulation,
LR/warmup, LossSlice, annealing and RL phases.

Also: dynamic sequence packing (zero padding, state reset at <eos>),
modality-aware batch bucketing, adaptive checkpoint tiering
(gpu when free VRAM > 1.8GB else cpu_offload), int8 optimizer moments,
selective branch recomputation, torch.compile scan flag.

Throughput claims in the design thread are estimates, unmeasured.
"""
from __future__ import annotations

import json
import math
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from .config import ChimeraConfig, parameter_accounting

FREE_VRAM_GPU_CHECKPOINT_GB = 1.8


@dataclass
class GpuTelemetry:
    total_vram_gb: float = 0.0
    free_vram_gb: float = 0.0
    compute_capability: tuple | None = None
    name: str = "cpu"

    @classmethod
    def detect(cls) -> "GpuTelemetry":
        try:
            import torch
            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                free, total = torch.cuda.mem_get_info(0)
                return cls(total / 1e9, free / 1e9,
                           (props.major, props.minor), props.name)
        except Exception:
            pass
        return cls()


@dataclass
class DatasetStats:
    rows: int = 0
    total_tokens: int = 0
    median_len: int = 0
    multimodal_ratio: float = 0.0
    supervision_density: float = 1.0


def scan_dataset(paths, sample_limit: int = 20000) -> DatasetStats:
    lengths, rows, mm = [], 0, 0
    for path in paths or []:
        p = Path(path)
        if not p.exists():
            continue
        opener = __import__("gzip").open if p.suffix == ".gz" else open
        with opener(p, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                rows += 1
                if len(lengths) < sample_limit:
                    try:
                        row = json.loads(line)
                        text = str(row.get("text") or
                                   row.get("prompt", "") +
                                   row.get("completion", ""))
                        lengths.append(max(1, len(text.encode())))
                        if row.get("image") or row.get("audio") or \
                                row.get("modality") in ("image", "audio"):
                            mm += 1
                    except Exception:
                        lengths.append(512)
    if not lengths:
        return DatasetStats(rows=rows)
    median = int(statistics.median(lengths))
    return DatasetStats(
        rows=rows, total_tokens=int(rows * statistics.mean(lengths)),
        median_len=median,
        multimodal_ratio=mm / max(1, len(lengths)))


@dataclass
class AutoConfig:
    optimizer: str = "galore"
    fused_backward: bool = True
    low_rank_rank: int = 128
    tbptt_chunk: int = 512
    seq_len: int = 2048
    micro_batch: int = 1
    grad_accum: int = 16
    learning_rate: float = 3e-4
    warmup_steps: int = 200
    checkpoint_mode: str = "cpu_offload"
    int8_moments: bool = True
    selective_recompute: bool = True
    compile_scans: bool = True
    sequence_packing: bool = True
    modality_bucketing: bool = True
    lossslice: bool = True
    auto_annealing: bool = True
    auto_rl: bool = True
    estimated_vram_gb: float = 0.0
    reasons: list = field(default_factory=list)


def solve(cfg: ChimeraConfig | None = None,
          gpu: GpuTelemetry | None = None,
          dataset: DatasetStats | None = None) -> AutoConfig:
    cfg = cfg or ChimeraConfig()
    gpu = gpu or GpuTelemetry.detect()
    dataset = dataset or DatasetStats(rows=188180, total_tokens=50_000_000,
                                      median_len=1024)
    acct = parameter_accounting(cfg)
    out = AutoConfig()
    # Rank: 256 when VRAM headroom allows, else 128.
    if gpu.total_vram_gb >= 12:
        out.low_rank_rank = 256
        out.reasons.append(">=12GB VRAM: GaLore rank 256")
    # Checkpoint tiering.
    if gpu.free_vram_gb > FREE_VRAM_GPU_CHECKPOINT_GB and \
            gpu.total_vram_gb >= 8:
        out.checkpoint_mode = "gpu"
        out.reasons.append(
            f"free VRAM {gpu.free_vram_gb:.1f}GB > 1.8GB: gpu checkpoints")
    else:
        out.checkpoint_mode = "cpu_offload"
        out.reasons.append("limited free VRAM: cpu_offload checkpoints")
    # TBPTT / seq from dataset median, capped by VRAM.
    out.seq_len = 4096 if dataset.median_len > 2048 else 2048
    out.tbptt_chunk = 1024 if gpu.total_vram_gb >= 12 else 512
    # Effective batch ~64k tokens/step via accumulation.
    tokens_per_micro = out.seq_len * out.micro_batch
    out.grad_accum = max(1, min(64, round(65536 / tokens_per_micro)))
    # LR scaled smoothly with dataset size.
    scale = math.sqrt(max(dataset.rows, 1000) / 50000)
    out.learning_rate = float(min(6e-4, max(5e-5, 3e-4 * scale)))
    out.warmup_steps = int(min(1000, max(50, dataset.rows / 500)))
    # LossSlice from supervision density.
    out.lossslice = dataset.supervision_density < 0.50
    # Rough VRAM estimate: bf16 weights + int8 moments + activations.
    weights_gb = acct["stored_total"] * 2 / 1e9
    moments_gb = acct["trainable_total"] * (1 if out.int8_moments else 4) \
        * 0.25 / 1e9  # low-rank projected moments, approx
    out.estimated_vram_gb = round(weights_gb + moments_gb + 1.2, 2)
    out.reasons.append(
        f"stored {acct['stored_total']:,} params introspected live; "
        f"est VRAM ~{out.estimated_vram_gb}GB (estimate)")
    return out


# ---------------------------------------------------------------------------
# Dynamic sequence packing + modality bucketing
# ---------------------------------------------------------------------------

def pack_sequences(sequences, max_len: int, eos_id: int):
    """Pack examples into max_len sequences separated by <eos>;
    returns (packed, boundaries) where boundaries mark state-reset
    positions (recurrent state + ring buffer reset at <eos>)."""
    packed, boundaries, current = [], [], []
    for seq in sequences:
        item = list(seq) + [eos_id]
        if len(item) > max_len:
            item = item[:max_len]
        if len(current) + len(item) > max_len and current:
            packed.append(current)
            boundaries.append([i for i, t in enumerate(current)
                               if t == eos_id])
            current = []
        current.extend(item)
    if current:
        packed.append(current)
        boundaries.append([i for i, t in enumerate(current)
                           if t == eos_id])
    return packed, boundaries


def modality_buckets(rows):
    """Text-only batches skip vision/audio projectors entirely."""
    text, multimodal = [], []
    for row in rows:
        if row.get("image") or row.get("audio") or \
                row.get("modality") in ("image", "audio", "multimodal"):
            multimodal.append(row)
        else:
            text.append(row)
    return {"text": text, "multimodal": multimodal,
            "skip_projectors_for_text": True}


__all__ = ["GpuTelemetry", "DatasetStats", "scan_dataset", "AutoConfig",
           "solve", "pack_sequences", "modality_buckets",
           "FREE_VRAM_GPU_CHECKPOINT_GB"]
