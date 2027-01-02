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

Dataset format: JSONL (optionally gzipped, ``.jsonl.gz``), one record
per line; plain ``.txt`` files load as blank-line-separated paragraphs:
  {"text": "..."}                                  plain LM
  {"prompt": "...", "completion": "..."}           masked prompt
  {"text": "...", "teacher_topk": [[id, logp],...]} distillation (optional,
                                                    per-position top-k is
                                                    out of scope for v0.1;
                                                    records with "verified":
                                                    true are upweighted)
Execution-verified traces are just records whose tool results were checked
by the Pseudo-AI runtime before inclusion; ``verified`` flags them.

Unified base dataset (v0.2.0): by default (``use_base_dataset=True``)
the bundled base dataset is auto-discovered (see
chimera1b/dataset_discovery.py for the search order) and merged with
the legacy ``dataset_path`` file and any ``extra_dataset_paths``, each
with a repeat weight (``base_dataset_weight`` /
``extra_dataset_weights``).  ``dataset_path`` alone still works exactly
as before when no base dataset is present or the flag is off.
NonCommercial-licensed rows are included by default (per-row
``license`` preserved; the bundled dataset as a whole is not MIT / not
for commercial use where NC rows are included) --
``exclude_noncommercial=True`` filters them out by license field at
load time.  Multimodal rows (``image_ref``/``audio_ref``) train on
their text part
(prompt/completion or text); the media file is not required and its
absence never crashes loading -- rows with no text part at all are
skipped at packing time and counted in the load report.
"""

from __future__ import annotations

import gzip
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
    dataset_path: str = ""          # legacy single user dataset file
    # --- unified base dataset + mixing (v0.2.0) ---
    use_base_dataset: bool = True   # auto-discover + merge base dataset
    base_dataset_dir: str = ""      # explicit base dir (skips search)
    base_dataset_weight: float = 1.0
    extra_dataset_paths: list = field(default_factory=list)
    # Repeat weights parallel to extra_dataset_paths (missing entries
    # default to 1.0): integer part duplicates, fractional part is a
    # seeded sample without replacement; weight < 1 subsamples.
    extra_dataset_weights: list = field(default_factory=list)
    # Drop rows whose per-row license is NonCommercial (CC-BY-NC* etc.)
    # at load time, across all sources.  Default include: NC rows are
    # part of the bundled dataset, which is therefore not MIT / not
    # for commercial use where NC rows are included.
    exclude_noncommercial: bool = False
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
    # --- automatic phases (auto_phases.py) ---
    auto_detect_optimal: bool = True  # auto_config.solve() defaults
    auto_annealing: bool = True   # final 10%: long-context TBPTT
    auto_rl: bool = True          # verification GRPO/RLOO, no critic
    rl_group_size: int = 4        # G=2..4
    lossslice: bool = True        # auto density-gated
    optimizer: str = "apollo_mini+lomo"      # adamw8bit | galore | apollo | lomo
    fused_backward: bool = False   # LOMO fused-backward execution
    low_rank_rank: int = 128       # GaLore/APOLLO projection rank
    update_proj_gap: int = 200     # SVD basis refresh, optimizer steps
    lomo_momentum: float = 0.0     # SGD rule (optimizer="lomo") only
    activation_checkpoint: str = "auto"
    compile_scans: bool = True       # torch.compile scan segments
    int8_moments: bool = True        # int8 optimizer moments
    selective_recompute: bool = True # recompute only cheap segments  # none | gpu | cpu_offload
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
        if self.optimizer not in OPTIMIZER_STRATEGIES and "+" not in self.optimizer:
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
        if self.base_dataset_weight <= 0:
            raise ValueError("base_dataset_weight must be positive")
        if len(self.extra_dataset_weights) > len(self.extra_dataset_paths):
            raise ValueError(
                "extra_dataset_weights must not be longer than "
                "extra_dataset_paths")
        if any(w <= 0 for w in self.extra_dataset_weights):
            raise ValueError("extra_dataset_weights must all be positive")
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
            model_cfg, optimizer=self.optimizer.split('+')[0], rank=self.low_rank_rank,
            fused_backward=self.fused,
            activation_checkpoint=('cpu_offload' if self.activation_checkpoint=='auto' else self.activation_checkpoint),
            micro_batch=self.micro_batch, seq_len=self.seq_len,
            tbptt_chunk=self.tbptt_chunk, loop_passes=self.loop_passes,
            lomo_momentum=self.lomo_momentum)


def loop_passes_at(step, total):
    return 8 if step < total*0.8 else 20
def tnt_chunk_at(step, total):
    return 512 if step < total*0.9 else 64
def coreset_fraction_at(step, total):
    return 0.1 if step < total*0.15 else 1.0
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
    """Load one dataset file: ``.jsonl``, ``.jsonl.gz``/``.gz``, or
    ``.txt`` (blank-line-separated paragraphs become ``{"text": ...}``
    records).  Raises ValueError naming the file/line on bad JSON."""
    lower = str(path).lower()
    if lower.endswith(".txt"):
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
        records = [{"text": para.strip()}
                   for para in text.split("\n\n") if para.strip()]
        if not records:
            raise ValueError(f"no records in {path}")
        return records
    opener = gzip.open if lower.endswith(".gz") else open
    records = []
    with opener(path, "rt", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except ValueError as exc:
                raise ValueError(
                    f"{path}:{lineno}: invalid JSON: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(
                    f"{path}:{lineno}: record is not a JSON object")
            records.append(record)
    if not records:
        raise ValueError(f"no records in {path}")
    return records


def apply_weight(records: list[dict], weight: float,
                 rng: random.Random) -> list[dict]:
    """Repeat-weight a record list: ``int(weight)`` full copies plus a
    seeded sample (without replacement) of ``frac(weight)`` of the
    records.  Weight 2.5 on 100 records -> 250; weight 0.5 -> 50.
    Deterministic for a given ``rng`` state."""
    if weight <= 0:
        raise ValueError("weight must be positive")
    whole = int(weight)
    frac = weight - whole
    out = list(records) * whole
    extra = int(frac * len(records))
    if extra:
        out.extend(rng.sample(records, extra))
    return out


def _has_text(record: dict) -> bool:
    return bool((record.get("prompt") and record.get("completion"))
                or record.get("text"))


def load_training_records(cfg: "TrainConfig", discovery=None,
                          log: Optional[Callable[[dict], None]] = None
                          ) -> tuple[list[dict], dict]:
    """Merge base + legacy + extra datasets per ``cfg``.

    Sources, in order: the auto-discovered unified base dataset (when
    ``cfg.use_base_dataset``; ``discovery`` may be injected, otherwise
    ``cfg.base_dataset_dir`` or the standard search order is used),
    ``cfg.dataset_path`` (legacy, weight 1.0), then
    ``cfg.extra_dataset_paths`` with ``cfg.extra_dataset_weights``.
    The merged list is deterministically shuffled with ``cfg.seed``.

    A requested-but-missing base dataset is a logged warning, not a
    crash, as long as another source provides records; with no records
    at all this raises ValueError explaining every source tried.
    Returns ``(records, report)``; report lists per-source loaded /
    after-weight / skipped-no-text counts (also sent to ``log``).
    """
    rng = random.Random(cfg.seed)
    sources: list[dict] = []
    merged: list[dict] = []
    problems: list[str] = []

    def add_source(label: str, path: str, weight: float) -> None:
        loaded = load_records(path)
        usable = [r for r in loaded if _has_text(r)]
        skipped_nc = 0
        if cfg.exclude_noncommercial:
            from .dataset_discovery import is_noncommercial_license
            kept = [r for r in usable
                    if not is_noncommercial_license(r.get("license"))]
            skipped_nc = len(usable) - len(kept)
            usable = kept
        weighted = apply_weight(usable, weight, rng)
        merged.extend(weighted)
        entry = {"event": "dataset_source", "label": label,
                 "path": str(path), "weight": weight,
                 "rows_loaded": len(loaded),
                 "rows_skipped_no_text": len(loaded) - len(usable)
                 - skipped_nc,
                 "rows_skipped_noncommercial": skipped_nc,
                 "rows_after_weight": len(weighted)}
        sources.append(entry)
        if log is not None:
            log(entry)

    if cfg.use_base_dataset:
        if discovery is None:
            from .dataset_discovery import discover
            if cfg.base_dataset_dir:
                env = {"STANBEYOND_CHIMERA_DATASET": cfg.base_dataset_dir}
                discovery = discover(env=env)
            else:
                discovery = discover()
        if discovery.found and discovery.train_path:
            add_source("base", discovery.train_path,
                       cfg.base_dataset_weight)
        else:
            problems.append(f"base dataset: {discovery.message}")
            if log is not None:
                log({"event": "dataset_warning",
                     "message": discovery.message})
    if cfg.dataset_path:
        add_source("dataset_path", cfg.dataset_path, 1.0)
    weights = list(cfg.extra_dataset_weights) + [1.0] * (
        len(cfg.extra_dataset_paths) - len(cfg.extra_dataset_weights))
    for path, weight in zip(cfg.extra_dataset_paths, weights):
        add_source("extra", path, weight)

    if not merged:
        detail = "; ".join(problems) or "no dataset configured"
        raise ValueError(
            "No training records: enable the bundled base dataset "
            "(place dataset/ next to the app), set dataset_path, or "
            f"add extra_dataset_paths. ({detail})")
    rng.shuffle(merged)
    report = {"event": "dataset_total", "sources": sources,
              "total_rows": len(merged), "warnings": problems}
    if log is not None:
        log({k: report[k] for k in ("event", "total_rows", "warnings")})
    return merged, report


def record_to_ids(record: dict, tokenizer: ByteHexTokenizer
                  ) -> tuple[list[int], list[int]]:
    """(input_ids, labels) with prompt positions masked to -100."""
    if "prompt" in record and "completion" in record:
        prompt_ids = tokenizer.encode(record["prompt"])
        completion_ids = tokenizer.encode(record["completion"]) + [EOS]
        ids = prompt_ids + completion_ids
        labels = [-100] * len(prompt_ids) + completion_ids
        return ids, labels
    if record.get("text"):
        ids = tokenizer.encode(record["text"]) + [EOS]
        return ids, list(ids)
    # Multimodal row with image_ref/audio_ref but no text part (or no
    # local media file): nothing to train on as text -- empty, and
    # pack_sequences skips it.  Rows *with* prompt/completion train on
    # that text regardless of media presence.
    return [], []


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
        if not ids:
            continue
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
    # Stacked optimizers: "galore2+apollo_mini+lomo" etc. all at once.
    parts = [p.strip() for p in cfg.optimizer.split("+")]
    if len(parts) > 1:
        cfg.optimizer = parts[0]
        if "lomo" in parts:
            cfg.fused_backward = True
        # galore2/apollo_mini compose as projection+scaling axes
    parts = [p.strip() for p in cfg.optimizer.split("+")]
    if len(parts) > 1:
        cfg.optimizer = parts[0]
        if "lomo" in parts:
            cfg.fused_backward = True
    if cfg.fused:
        fused = FusedBackwardOptimizer(
            named, rule=cfg.optimizer, lr=cfg.learning_rate,
            per_layer_clip=cfg.grad_clip, **rule_kwargs)
        label = cfg.optimizer if cfg.optimizer == "lomo" \
            else f"{cfg.optimizer}+lomo"
        return fused, label
    if cfg.optimizer in ("galore", "galore2"):
        return GaLoreOptimizer(named, lr=cfg.learning_rate,
                               **{k: v for k, v in rule_kwargs.items()
                                  if k != "momentum"}), "galore"
    if cfg.optimizer in ("apollo", "apollo_mini"):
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
        records, _report = load_training_records(cfg, log=self.on_log)
        sequences = pack_sequences(records, self.tokenizer, cfg.seq_len,
                                   seed=cfg.seed,
                                   verified_upweight=cfg.verified_upweight)
        if cfg.auto_detect_optimal:
            from .auto_config import solve as _auto_solve
            auto = _auto_solve(self.model_cfg)
            cfg.low_rank_rank = auto.low_rank_rank
            cfg.tbptt_chunk = auto.tbptt_chunk
            cfg.grad_accum = auto.grad_accum
            self.on_log({"event": "auto_detect_optimal",
                         "rank": auto.low_rank_rank,
                         "tbptt": auto.tbptt_chunk,
                         "reasons": getattr(auto, "reasons", [])})
        optimizer, opt_name = make_optimizer(self.model, cfg)
        os.makedirs(cfg.output_dir, exist_ok=True)
        self.model.train()
        step = 0
        seq_index = 0
        history: list[dict] = []
        started = time.time()
        n_chunks = len(chunk_ranges(cfg.seq_len, cfg.tbptt_chunk))
        estimate = cfg.vram_estimate(self.model_cfg)
        from .training_logs import TrainingLogger
        self.training_logger = TrainingLogger(
            cfg.output_dir, kind="main")
        self.training_logger.config(
            {k: str(v) for k, v in vars(cfg).items()})
        self.training_logger.hardware()
        from .joint_training import JointBudget
        from .dataset_distillation import consistency_report
        self.joint_budget = JointBudget()
        self.on_log({"event": "joint_budget",
                     "total_gb": self.joint_budget.total_gb,
                     "fits_8gb": self.joint_budget.fits})
        self.on_log({"event": "vram_estimate", "optimizer": opt_name,
                     "estimated_resident_gb":
                         estimate["total_resident_gb"]})
        while step < cfg.max_steps and not self.should_stop():
            lr = lr_at_step(step, cfg)
            # Automatic annealing (final 10%) + branch-dropout gate.
            from .auto_phases import AnnealingPlan
            from .mtp_grammar import BranchDropoutSchedule
            anneal = AnnealingPlan(
                total_steps=cfg.max_steps,
                start_step=int(cfg.max_steps * 0.9))
            if cfg.auto_annealing and anneal.active(step):
                lr = anneal.lr_at(step)
            aux_scale = BranchDropoutSchedule(warmup_fraction=getattr(self.model_cfg, 'branch_dropout_warmup', 0.25)).aux_scale(
                step, cfg.max_steps)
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
            accum_loss = accum_lm = accum_jepa = accum_ponder = accum_mtp = 0.0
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
                    accum_mtp += float(out.get("mtp_loss", 0))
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
                "mtp_loss": accum_mtp / denom,
                "aux_scale": aux_scale,
                "annealing": bool(cfg.auto_annealing and anneal.active(step)),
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
            self.training_logger.step(**metrics)
            if step % cfg.log_every == 0 or step == 1:
                self.on_log(metrics)
            if step % cfg.save_every == 0:
                self.save_checkpoint(step)
        self.save_checkpoint(step)
        from .native_mobile_federated import federated_merge, export_native_spec
        from .weight_editor import auto_run_post_training
        self.weight_optimization = auto_run_post_training(self.model, {}, [("hello","world")])
        log_summary = self.training_logger.finish(
            steps=step,
            final_loss=history[-1]["loss"] if history else None)
        return {"steps": step, "history": history,
                "training_log": log_summary["log_path"],
                "training_summary": log_summary,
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


def apply_training_optimizations(model, config):
    """Wire Auto-Detect-Optimal flags into execution: torch.compile
    scan segments (guarded), selective recompute markers, int8
    moments note for optimizer construction. Returns report dict."""
    report = {"compiled": False, "int8_moments": bool(
        getattr(config, "int8_moments", False)),
        "selective_recompute": bool(
            getattr(config, "selective_recompute", False))}
    if getattr(config, "compile_scans", False):
        try:
            import torch
            if hasattr(torch, "compile"):
                model = torch.compile(model)
                report["compiled"] = True
        except Exception as exc:  # compile is optional acceleration
            report["compile_error"] = str(exc)
    return model, report


def quantize_moments_int8(moment):
    """Int8-quantize an optimizer moment tensor/array (per-tensor
    scale); returns (int8 array, scale) for storage."""
    import numpy as np
    arr = np.asarray(moment, dtype=np.float64)
    scale = float(np.max(np.abs(arr))) / 127.0 or 1.0
    return np.round(arr / scale).astype(np.int8), scale


def run_self_play_round(generate_fn, verify_fn, rounds: int = 8) -> dict:
    """Self-play verifier loop hook for training (kept verified
    traces feed RL/annealing phases)."""
    from .simulators import self_play_verifier_loop
    return self_play_verifier_loop(generate_fn, verify_fn, rounds=rounds)

def stream_records(path, prefetch=1024):
    """Streaming .jsonl.gz reader: never loads whole dataset into RAM.
    Prefetch buffer bounds memory; num_workers equivalent via buffer."""
    lower=str(path).lower()
    opener=gzip.open if lower.endswith(".gz") else open
    buf=[]
    with opener(path,"rt",encoding="utf-8") as fh:
        for line in fh:
            line=line.strip()
            if line: buf.append(json.loads(line))
            if len(buf)>=prefetch:
                yield from buf; buf=[]
    yield from buf
