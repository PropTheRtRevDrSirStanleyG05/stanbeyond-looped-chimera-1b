"""Training for Looped Chimera 1B on an 8GB card (RTX 3070 class).

Recipe (from the design thread): bf16, gradient checkpointing, 8-bit AdamW
(bitsandbytes when available, plain AdamW fallback with a loud warning),
truncated BPTT over chunks with recurrent state carried (detached) between
chunks, train at 8-16 loop passes with sequence length 2048-4096, and
distillation from teacher records + execution-verified traces.  Combined
loss: LM (or distillation KL) + JEPA aux + ACT ponder cost.  Router
balancing is auxiliary-loss-free (bias controller), so there is no router
loss term by design.

Memory honesty (1.084B stored / 1.075B trainable params): this trainer
uses *pure bf16* weights and gradients (no fp32 master copy -- an fp32
master + fp32 grads alone would exceed 8GB).  bf16 weights 2.17GB + bf16
grads 2.17GB + 8-bit Adam states 2.15GB = 6.49GB resident before
activations, which is borderline on 8GB; the default optimizer is
therefore bitsandbytes *Paged*AdamW8bit, which pages optimizer state to
CPU RAM under memory pressure, bringing the steady resident total to
~4.3GB + checkpointed activations (~0.6-1.0GB at seq 2048, micro-batch 1,
12 passes) + CUDA context/fragmentation (~0.5GB) ~= 5.4-5.8GB.  Full
arithmetic in docs/ARCHITECTURE.md.  The trainer reports measured peak
VRAM rather than promising a number.

Dataset format: JSONL, one record per line:
  {"text": "..."}                                  plain LM
  {"prompt": "...", "completion": "..."}           masked prompt
  {"text": "...", "teacher_topk": [[id, logp],...]} distillation (optional,
                                                    per-position top-k is
                                                    out of scope for v0.1;
                                                    records with "verified":
                                                    true are upweighted)
Execution-verified traces are just records whose tool results were checked
by the Pseudo-AI runtime before inclusion; ``verified`` flags them.
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

try:
    import torch
    import torch.nn.functional as F
    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    F = None  # type: ignore
    _HAS_TORCH = False

from .config import ChimeraConfig
from .tokenizer import ByteHexTokenizer, EOS


@dataclass
class TrainConfig:
    dataset_path: str = ""
    output_dir: str = "checkpoints"
    seq_len: int = 2048
    micro_batch: int = 1
    grad_accum: int = 16
    loop_passes: int = 12          # train at 8-16 passes
    adaptive_loops: bool = False   # ACT during training (ponder loss on)
    learning_rate: float = 3e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 200
    max_steps: int = 10000
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    bf16: bool = True
    gradient_checkpointing: bool = True
    eight_bit_adam: bool = True
    tbptt_chunk: int = 512         # truncated BPTT chunk length
    verified_upweight: float = 2.0
    seed: int = 0
    save_every: int = 500
    log_every: int = 10


def chunk_ranges(seq_len: int, chunk: int) -> list[tuple[int, int]]:
    """Truncated-BPTT chunk boundaries covering [0, seq_len)."""
    if chunk <= 0:
        raise ValueError("chunk must be positive")
    return [(s, min(s + chunk, seq_len)) for s in range(0, seq_len, chunk)]


def lr_at_step(step: int, cfg: TrainConfig) -> float:
    """Linear warmup, cosine decay to min_lr_ratio * peak."""
    if step < cfg.warmup_steps:
        return cfg.learning_rate * (step + 1) / max(1, cfg.warmup_steps)
    progress = (step - cfg.warmup_steps) / max(
        1, cfg.max_steps - cfg.warmup_steps)
    progress = min(progress, 1.0)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return cfg.learning_rate * (
        cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * cosine)


def load_records(path: str) -> list[dict]:
    records = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if not records:
        raise ValueError(f"no records in {path}")
    return records


def record_to_ids(record: dict, tokenizer: ByteHexTokenizer
                  ) -> tuple[list[int], list[int]]:
    """(input_ids, labels) with prompt positions masked to -100."""
    if "prompt" in record and "completion" in record:
        prompt_ids = tokenizer.encode(record["prompt"])
        completion_ids = tokenizer.encode(record["completion"]) + [EOS]
        ids = prompt_ids + completion_ids
        labels = [-100] * len(prompt_ids) + completion_ids
        return ids, labels
    ids = tokenizer.encode(record["text"]) + [EOS]
    return ids, list(ids)


def pack_sequences(records: list[dict], tokenizer: ByteHexTokenizer,
                   seq_len: int, seed: int = 0,
                   verified_upweight: float = 2.0
                   ) -> list[tuple[list[int], list[int]]]:
    """Pack records into fixed-length training sequences (byte-level, so
    packing is exact concatenation with EOS separators).  Verified traces
    are duplicated proportionally to ``verified_upweight``."""
    rng = random.Random(seed)
    pool: list[tuple[list[int], list[int]]] = []
    for record in records:
        ids, labels = record_to_ids(record, tokenizer)
        copies = 1
        if record.get("verified"):
            copies = max(1, round(verified_upweight))
        pool.extend([(ids, labels)] * copies)
    rng.shuffle(pool)
    sequences: list[tuple[list[int], list[int]]] = []
    cur_ids: list[int] = []
    cur_labels: list[int] = []
    for ids, labels in pool:
        pos = 0
        while pos < len(ids):
            room = seq_len - len(cur_ids)
            take = min(room, len(ids) - pos)
            cur_ids.extend(ids[pos:pos + take])
            cur_labels.extend(labels[pos:pos + take])
            pos += take
            if len(cur_ids) == seq_len:
                sequences.append((cur_ids, cur_labels))
                cur_ids, cur_labels = [], []
    if cur_ids:
        pad = seq_len - len(cur_ids)
        sequences.append((cur_ids + [EOS] * pad,
                          cur_labels + [-100] * pad))
    return sequences


def make_optimizer(model, cfg: TrainConfig):
    """8-bit AdamW via bitsandbytes when available; otherwise AdamW with a
    printed warning (memory will be higher -- see module docstring)."""
    params = [p for p in model.parameters() if p.requires_grad]
    if cfg.eight_bit_adam:
        try:
            import bitsandbytes as bnb
            return bnb.optim.PagedAdamW8bit(
                params, lr=cfg.learning_rate,
                weight_decay=cfg.weight_decay), "paged_adamw8bit"
        except ImportError:
            print("[trainer] WARNING: bitsandbytes not installed; falling "
                  "back to torch AdamW (optimizer state ~8 bytes/param "
                  "instead of ~2). Install bitsandbytes for 8GB training.")
    return torch.optim.AdamW(params, lr=cfg.learning_rate,
                             weight_decay=cfg.weight_decay,
                             betas=(0.9, 0.95)), "adamw"


def _detach_states(states):
    """Detach recurrent state between TBPTT chunks (truncation point)."""
    if states is None:
        return None
    out = []
    for block_state in states:
        detached = {}
        for name, value in (block_state or {}).items():
            if value is None:
                detached[name] = None
            elif isinstance(value, tuple):
                detached[name] = tuple(
                    v.detach() if hasattr(v, "detach") else v for v in value)
            elif hasattr(value, "detach"):
                detached[name] = value.detach()
            else:
                detached[name] = value  # ROSA history lists
        out.append(detached)
    return out


class Trainer:
    """Single-GPU trainer.  ``on_log`` receives metric dicts (the GUI hooks
    here); ``should_stop`` is polled each step for the GUI stop button."""

    def __init__(self, model_cfg: Optional[ChimeraConfig] = None,
                 train_cfg: Optional[TrainConfig] = None,
                 on_log: Optional[Callable[[dict], None]] = None,
                 should_stop: Optional[Callable[[], bool]] = None):
        if not _HAS_TORCH:
            raise ImportError("trainer requires PyTorch")
        from .model import LoopedChimera
        self.model_cfg = model_cfg or ChimeraConfig()
        self.cfg = train_cfg or TrainConfig()
        self.on_log = on_log or (lambda metrics: print(metrics))
        self.should_stop = should_stop or (lambda: False)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = LoopedChimera(self.model_cfg).to(self.device)
        if self.cfg.bf16 and self.device == "cuda":
            # Pure-bf16 training: no fp32 master weights (see docstring).
            self.model = self.model.to(torch.bfloat16)
        self.model.gradient_checkpointing = \
            self.cfg.gradient_checkpointing
        self.tokenizer = ByteHexTokenizer()

    def _batch(self, sequences, index: int):
        batch = [sequences[(index + i) % len(sequences)]
                 for i in range(self.cfg.micro_batch)]
        ids = torch.tensor([b[0] for b in batch], dtype=torch.long,
                           device=self.device)
        labels = torch.tensor([b[1] for b in batch], dtype=torch.long,
                              device=self.device)
        return ids, labels

    def train(self) -> dict:
        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        records = load_records(cfg.dataset_path)
        sequences = pack_sequences(records, self.tokenizer, cfg.seq_len,
                                   seed=cfg.seed,
                                   verified_upweight=cfg.verified_upweight)
        optimizer, opt_name = make_optimizer(self.model, cfg)
        os.makedirs(cfg.output_dir, exist_ok=True)
        self.model.train()
        step = 0
        seq_index = 0
        history: list[dict] = []
        started = time.time()
        while step < cfg.max_steps and not self.should_stop():
            lr = lr_at_step(step, cfg)
            for group in optimizer.param_groups:
                group["lr"] = lr
            accum_loss = accum_lm = accum_jepa = accum_ponder = 0.0
            optimizer.zero_grad(set_to_none=True)
            for _ in range(cfg.grad_accum):
                ids, labels = self._batch(sequences, seq_index)
                seq_index += cfg.micro_batch
                states = None
                # Truncated BPTT: forward chunk by chunk, state carried
                # detached; loss summed over chunks.
                chunk_loss = None
                for start, end in chunk_ranges(cfg.seq_len, cfg.tbptt_chunk):
                    chunk_ids = ids[:, start:end]
                    chunk_labels = labels[:, start:end]
                    autocast = torch.autocast(
                        device_type="cuda" if self.device == "cuda" else "cpu",
                        dtype=torch.bfloat16,
                        enabled=cfg.bf16 and self.device == "cuda")
                    with autocast:
                        out = self.model(
                            chunk_ids,
                            n_passes=None if cfg.adaptive_loops
                            else cfg.loop_passes,
                            adaptive=cfg.adaptive_loops,
                            states=states, labels=chunk_labels,
                            return_aux=True)
                    states = _detach_states(out["states"])
                    loss = out["loss"] / cfg.grad_accum / max(
                        1, len(chunk_ranges(cfg.seq_len, cfg.tbptt_chunk)))
                    loss.backward()
                    chunk_loss = out
                    accum_loss += float(out["loss"].detach())
                    accum_lm += float(out["lm_loss"].detach())
                    accum_jepa += float(out["jepa_loss"].detach())
                    accum_ponder += float(out["ponder_cost"].detach())
                # auxiliary-loss-free router bias update from last chunk
                with torch.no_grad():
                    for block_idx, block in enumerate(self.model.blocks):
                        loads = chunk_loss["aux"].get(
                            f"block{block_idx}.expert_loads") \
                            if "aux" in chunk_loss else None
                        if loads is not None:
                            block.moe.update_biases(loads)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), cfg.grad_clip)
            optimizer.step()
            self.model.update_jepa_ema()
            step += 1
            denom = cfg.grad_accum * len(
                chunk_ranges(cfg.seq_len, cfg.tbptt_chunk))
            metrics = {
                "step": step, "loss": accum_loss / denom,
                "lm_loss": accum_lm / denom,
                "jepa_loss": accum_jepa / denom,
                "ponder": accum_ponder / denom,
                "lr": lr, "grad_norm": float(grad_norm),
                "optimizer": opt_name, "device": self.device,
                "elapsed_s": time.time() - started,
            }
            if self.device == "cuda":
                metrics["vram_gb"] = torch.cuda.max_memory_allocated() / 1e9
            history.append(metrics)
            if step % cfg.log_every == 0 or step == 1:
                self.on_log(metrics)
            if step % cfg.save_every == 0:
                self.save_checkpoint(step)
        self.save_checkpoint(step)
        return {"steps": step, "history": history,
                "final": history[-1] if history else {}}

    def save_checkpoint(self, step: int) -> str:
        os.makedirs(self.cfg.output_dir, exist_ok=True)
        path = os.path.join(self.cfg.output_dir, f"checkpoint-{step}.pt")
        torch.save({
            "step": step,
            "model_config": self.model_cfg.to_dict(),
            "state_dict": self.model.state_dict(),
        }, path)
        return path

    def load_checkpoint(self, path: str) -> int:
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["state_dict"])
        return int(checkpoint.get("step", 0))
