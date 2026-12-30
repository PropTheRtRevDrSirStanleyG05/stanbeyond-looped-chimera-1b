"""Training for Looped Chimera 1B on an 8GB card (RTX 3070 class).

Recipe: pure bf16 (no fp32 master copy -- fp32 master + grads alone
would exceed 8GB), truncated BPTT over chunks with recurrent state
carried detached between chunks, train at 8-16 loop passes, seq
2048-4096, distillation from teacher records + execution-verified
traces.  Combined loss: chunked-CE LM + JEPA aux + ACT ponder cost.
Router balancing is auxiliary-loss-free (bias controller), so there is
no router loss term by design.

Memory axes (chimera1b/optimizers.py, checkpointing.py, losses.py):

* Update rule: ``adamw8bit`` (bitsandbytes PagedAdamW8bit standard;
  per-tensor int8 Adam in fused mode) | ``galore`` | ``apollo``
  (low-rank projected Adam state) | ``lomo`` (legacy SGD rule).
* Execution: standard step vs LOMO fused-backward (``fused_backward``:
  per-parameter grad hook updates in place and frees ``.grad``; the
  gradient buffer is never resident).  Orthogonal: galore+lomo and
  apollo+lomo are the lowest-VRAM Adam-family combos.
* Activation checkpointing: ``none`` | ``gpu`` | ``cpu_offload``
  (boundary activations in CPU RAM, reloaded for backward recompute).
* Fused chunked cross-entropy by default; optional Liger-Kernel fused
  linear CE behind a flag with clean fallback.

Default combo for Stanley's RTX 3070: GaLore rank 128 + CPU-offloaded
activation checkpoints + chunked CE, standard execution (keeps global
grad clipping and gradient accumulation in VRAM): estimated resident
~5.92GB (computed in optimizers.vram_accounting, asserted in tests).
Galore+fused drops that to ~3.79GB at the cost of per-layer-only
clipping and CPU-RAM gradient accumulation buffers.  The trainer
reports measured peak VRAM rather than promising a number.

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
from .optimizers import (ACTIVATION_CHECKPOINT_MODES, OPTIMIZER_STRATEGIES,
                         vram_accounting)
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
    grad_clip: float = 1.0         # global clip (standard execution);
                                   # per-layer clip in fused mode
    bf16: bool = True
    # --- memory axes (see module docstring) ---
    optimizer: str = "galore"      # adamw8bit | galore | apollo | lomo
    fused_backward: bool = False   # LOMO fused-backward execution
    low_rank_rank: int = 128       # GaLore/APOLLO projection rank
    update_proj_gap: int = 200     # SVD basis refresh, optimizer steps
    lomo_momentum: float = 0.0     # SGD rule (optimizer="lomo") only
    activation_checkpoint: str = "cpu_offload"  # none | gpu | cpu_offload
    use_chunked_ce: bool = True
    ce_chunk_size: int = 1024
    ce_z_loss_weight: float = 0.0
    logit_softcap: float = 0.0
    use_liger: bool = False
    # Legacy fields, kept for compatibility: gradient_checkpointing maps
    # to activation_checkpoint gpu/none when explicitly set;
    # eight_bit_adam must agree with optimizer when explicitly set.
    gradient_checkpointing: Optional[bool] = None
    eight_bit_adam: Optional[bool] = None
    tbptt_chunk: int = 512         # truncated BPTT chunk length
    verified_upweight: float = 2.0
    seed: int = 0
    save_every: int = 500
    log_every: int = 10

    def __post_init__(self) -> None:
        if self.optimizer not in OPTIMIZER_STRATEGIES:
            raise ValueError(
                f"optimizer must be one of {OPTIMIZER_STRATEGIES}, "
                f"got {self.optimizer!r}")
        if self.activation_checkpoint not in ACTIVATION_CHECKPOINT_MODES:
            raise ValueError(
                f"activation_checkpoint must be one of "
                f"{ACTIVATION_CHECKPOINT_MODES}, "
                f"got {self.activation_checkpoint!r}")
        if self.low_rank_rank <= 0:
            raise ValueError("low_rank_rank must be positive")
        if self.update_proj_gap <= 0:
            raise ValueError("update_proj_gap must be positive")
        if self.ce_chunk_size <= 0:
            raise ValueError("ce_chunk_size must be positive")
        if self.optimizer == "lomo":
            # Legacy name = SGD rule; fused execution is implied.
            self.fused_backward = True
        if self.eight_bit_adam is not None:
            if self.eight_bit_adam and self.optimizer != "adamw8bit":
                raise ValueError(
                    "eight_bit_adam=True conflicts with "
                    f"optimizer={self.optimizer!r}; set "
                    "optimizer='adamw8bit' or drop eight_bit_adam")
            if not self.eight_bit_adam and self.optimizer == "adamw8bit":
                raise ValueError(
                    "eight_bit_adam=False conflicts with "
                    "optimizer='adamw8bit'; pick galore/apollo/lomo")
        if self.gradient_checkpointing is not None:
            mapped = "gpu" if self.gradient_checkpointing else "none"
            if mapped != self.activation_checkpoint and \
                    self.activation_checkpoint != "cpu_offload":
                raise ValueError(
                    "gradient_checkpointing conflicts with "
                    f"activation_checkpoint={self.activation_checkpoint!r}")
            if self.activation_checkpoint == "cpu_offload" and \
                    not self.gradient_checkpointing:
                raise ValueError(
                    "gradient_checkpointing=False conflicts with "
                    "activation_checkpoint='cpu_offload'")
            if self.activation_checkpoint != "cpu_offload":
                self.activation_checkpoint = mapped

    @property
    def fused(self) -> bool:
        return self.fused_backward or self.optimizer == "lomo"

    def vram_estimate(self, model_cfg: Optional[ChimeraConfig] = None
                      ) -> dict:
        return vram_accounting(
            model_cfg, optimizer=self.optimizer, rank=self.low_rank_rank,
            fused_backward=self.fused,
            activation_checkpoint=self.activation_checkpoint,
            micro_batch=self.micro_batch, seq_len=self.seq_len,
            tbptt_chunk=self.tbptt_chunk, loop_passes=self.loop_passes,
            lomo_momentum=self.lomo_momentum)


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
    """Build the optimizer for the configured update-rule x execution
    axes.  Returns (optimizer, display_name).  Fused execution returns a
    FusedBackwardOptimizer (begin_step/set_lr/finish_step lifecycle);
    standard execution returns a torch.optim.Optimizer."""
    from .optimizers import (ApolloOptimizer, FusedBackwardOptimizer,
                             GaLoreOptimizer)
    named = [(n, p) for n, p in model.named_parameters()
             if p.requires_grad]
    rule_kwargs = dict(rank=cfg.low_rank_rank,
                       update_proj_gap=cfg.update_proj_gap,
                       weight_decay=cfg.weight_decay,
                       momentum=cfg.lomo_momentum)
    if cfg.fused:
        fused = FusedBackwardOptimizer(
            named, rule=cfg.optimizer, lr=cfg.learning_rate,
            per_layer_clip=cfg.grad_clip, **rule_kwargs)
        label = cfg.optimizer if cfg.optimizer == "lomo" \
            else f"{cfg.optimizer}+lomo"
        return fused, label
    if cfg.optimizer == "galore":
        return GaLoreOptimizer(named, lr=cfg.learning_rate,
                               **{k: v for k, v in rule_kwargs.items()
                                  if k != "momentum"}), "galore"
    if cfg.optimizer == "apollo":
        return ApolloOptimizer(named, lr=cfg.learning_rate,
                               **{k: v for k, v in rule_kwargs.items()
                                  if k != "momentum"}), "apollo"
    # adamw8bit, standard execution
    params = [p for _n, p in named]
    try:
        import bitsandbytes as bnb
        return bnb.optim.PagedAdamW8bit(
            params, lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay), "paged_adamw8bit"
    except ImportError:
        print("[trainer] WARNING: bitsandbytes not installed; falling "
              "back to torch AdamW (optimizer state ~8 bytes/param "
              "instead of ~2). Install bitsandbytes for 8GB training, "
              "or use galore/apollo which need no extra dependency.")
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
        self.model.activation_checkpoint = \
            self.cfg.activation_checkpoint
        self.model.use_chunked_ce = self.cfg.use_chunked_ce
        self.model.ce_chunk_size = self.cfg.ce_chunk_size
        self.model.ce_z_loss_weight = self.cfg.ce_z_loss_weight
        self.model.logit_softcap = self.cfg.logit_softcap
        self.model.use_liger = self.cfg.use_liger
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
        n_chunks = len(chunk_ranges(cfg.seq_len, cfg.tbptt_chunk))
        estimate = cfg.vram_estimate(self.model_cfg)
        self.on_log({"event": "vram_estimate", "optimizer": opt_name,
                     "estimated_resident_gb":
                         estimate["total_resident_gb"]})
        while step < cfg.max_steps and not self.should_stop():
            lr = lr_at_step(step, cfg)
            if cfg.fused:
                # LR schedule advances once per optimizer step; hooks
                # apply updates during the backwards below.
                optimizer.set_lr(lr)
                optimizer.begin_step(
                    expected_backwards=cfg.grad_accum * n_chunks)
            else:
                for group in optimizer.param_groups:
                    group["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
            accum_loss = accum_lm = accum_jepa = accum_ponder = 0.0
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
                            return_aux=True, return_logits=False)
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
            if cfg.fused:
                # No global clip (grads already freed; per-layer clip
                # ran in the hook) and no step() -- updates happened
                # during backward.  finish_step flushes partial
                # accumulation and decays gradless parameters.
                fused_stats = optimizer.finish_step()
                grad_norm = float("nan")
            else:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), cfg.grad_clip)
                optimizer.step()
                fused_stats = None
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
                "activation_checkpoint": cfg.activation_checkpoint,
                "estimated_resident_gb":
                    estimate["total_resident_gb"],
                "elapsed_s": time.time() - started,
            }
            if fused_stats is not None:
                metrics["fused_updated"] = fused_stats["updated"]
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
