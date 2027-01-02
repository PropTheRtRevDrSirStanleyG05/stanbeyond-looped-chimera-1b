"""Windows training GUI (Tkinter, standard library only).

No terminal required: unified base-dataset panel (auto-detected
status, "Use bundled base dataset" checkbox, hash verification,
manifest-only source downloads), your own dataset files (legacy single
file + "Add dataset..." multi-file list, .jsonl/.jsonl.gz/.txt), loop
count, context length, optimizer dropdown (adamw8bit / galore /
apollo / lomo) + "LOMO fused-backward" checkbox (orthogonal execution
axis -- galore+lomo is the lowest-VRAM Adam combo), low-rank rank,
activation-checkpoint mode dropdown, chunked-CE/Liger checkboxes, live
estimated-resident-VRAM display that updates with selections,
start/stop, live loss/VRAM.

Importing this module never requires a display -- tkinter is imported
inside ``main()`` and the controller logic (validation, metric
formatting, VRAM estimate, download threading) is pure Python and
unit-tested headless.

Run:  python -m chimera1b.trainer_gui
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from typing import Optional

from .dataset_discovery import (NC_NOTICE, complete_local_dataset,
                                discover, download_manifest_source,
                                list_local_completion_sources,
                                list_manifest_only_sources, verify_hashes)
from .optimizers import ACTIVATION_CHECKPOINT_MODES, OPTIMIZER_STRATEGIES
from .trainer import TrainConfig

DATASET_FILETYPES = [("Datasets", "*.jsonl *.jsonl.gz *.gz *.txt"),
                     ("JSONL", "*.jsonl"), ("All", "*.*")]


@dataclass
class GuiSettings:
    dataset_path: str = ""            # legacy single user dataset
    # Unified base dataset: the GUI runs discovery at startup and sets
    # base_dataset_available/status; validate() trusts these fields so
    # it stays deterministic and headless.
    use_base_dataset: bool = True
    base_dataset_available: bool = False
    base_dataset_status: str = ""
    extra_dataset_paths: list = field(default_factory=list)
    extra_dataset_weights: list = field(default_factory=list)
    exclude_noncommercial: bool = False  # commercial-use NC filter
    output_dir: str = "checkpoints"
    loop_passes: int = 8
    seq_len: int = 2048
    max_steps: int = 10000
    learning_rate: float = 3e-4
    micro_batch: int = 1
    grad_accum: int = 16
    optimizer: str = "apollo_mini+lomo"
    fused_backward: bool = False   # LOMO fused-backward checkbox
    low_rank_rank: int = 128
    activation_checkpoint: str = "auto"
    use_chunked_ce: bool = True
    use_liger: bool = False
    # v0.3.0 design round toggles
    internal_pseudo: bool = True
    central_executive: bool = True
    bm25_ring_injection: bool = True
    translator_mode: str = "off"  # off|passthrough|offline|web
    live_plasticity: bool = True
    auto_annealing: bool = True
    auto_rl: bool = True
    blended_chimera: bool = True
    lossslice: bool = True
    generation_mode: str = "autoregressive"
    live_consolidation: bool = True
    media_render: bool = False       # lazy media diffusion panel
    media_stream_to_disk: bool = True
    joint_media_training: bool = True  # train main+media together <8GB
    identity_dir: str = ""  # Soul.md/Memory.md/Personality.md folder

    def validate(self) -> list[str]:
        """Human-readable problems; empty list means ready to train."""
        problems = []
        have_data = bool(
            (self.use_base_dataset and self.base_dataset_available)
            or self.dataset_path or self.extra_dataset_paths)
        if not have_data:
            problems.append(
                "No training data: enable the bundled base dataset, "
                "pick your own dataset file, or add dataset files.")
        if self.dataset_path and not os.path.isfile(self.dataset_path):
            problems.append(f"Dataset not found: {self.dataset_path}")
        for path in self.extra_dataset_paths:
            if not os.path.isfile(path):
                problems.append(f"Added dataset not found: {path}")
        if not 8 <= self.loop_passes <= 32:
            problems.append("Loop passes should be 8-32 "
                            "(train at 8-16 on 8GB).")
        if self.seq_len not in (1024, 2048, 3072, 4096):
            problems.append("Context length should be 1024/2048/3072/4096.")
        if self.max_steps <= 0:
            problems.append("Max steps must be positive.")
        if not 0 < self.learning_rate < 0.01:
            problems.append("Learning rate looks wrong (try 0.0003).")
        if self.micro_batch < 1 or self.grad_accum < 1:
            problems.append("Batch sizes must be at least 1.")
        if self.optimizer not in OPTIMIZER_STRATEGIES:
            problems.append(
                f"Optimizer should be one of {OPTIMIZER_STRATEGIES}.")
        if self.activation_checkpoint not in ACTIVATION_CHECKPOINT_MODES:
            problems.append(
                "Activation checkpoint should be one of "
                f"{ACTIVATION_CHECKPOINT_MODES}.")
        if self.translator_mode not in ("off", "passthrough",
                                        "offline", "web"):
            problems.append("Translator mode should be "
                            "off/passthrough/offline/web.")
        if self.low_rank_rank not in (64, 128, 256):
            problems.append("Low-rank rank should be 64/128/256.")
        return problems

    def vram_estimate_text(self) -> str:
        """Estimated resident VRAM for current selections (computed,
        see optimizers.vram_accounting).  Headless-safe."""
        try:
            estimate = self.to_train_config().vram_estimate()
        except ValueError as exc:
            return f"VRAM estimate unavailable: {exc}"
        label = self.optimizer + (
            "+lomo" if self.fused_backward
            and self.optimizer != "lomo" else "")
        return (f"Estimated resident VRAM ({label}, "
                f"{self.activation_checkpoint} checkpoints): "
                f"~{estimate['total_resident_gb']:.2f} GB of 8 GB")

    def to_train_config(self) -> TrainConfig:
        return TrainConfig(
            dataset_path=self.dataset_path, output_dir=self.output_dir,
            use_base_dataset=self.use_base_dataset,
            extra_dataset_paths=list(self.extra_dataset_paths),
            extra_dataset_weights=list(self.extra_dataset_weights),
            exclude_noncommercial=self.exclude_noncommercial,
            seq_len=self.seq_len, micro_batch=self.micro_batch,
            grad_accum=self.grad_accum, loop_passes=self.loop_passes,
            learning_rate=self.learning_rate, max_steps=self.max_steps,
            optimizer=self.optimizer,
            fused_backward=self.fused_backward,
            low_rank_rank=self.low_rank_rank,
            activation_checkpoint=self.activation_checkpoint,
            use_chunked_ce=self.use_chunked_ce,
            use_liger=self.use_liger,
            auto_annealing=self.auto_annealing, auto_rl=self.auto_rl,
            lossslice=self.lossslice)

    def to_model_config(self):
        from .config import ChimeraConfig
        return ChimeraConfig(
            internal_pseudo=self.internal_pseudo,
            bm25_ring_injection=self.bm25_ring_injection,
            blended_chimera=self.blended_chimera,
            generation_mode=self.generation_mode,
            live_consolidation=self.live_consolidation)


def format_metrics(metrics: dict) -> str:
    if metrics.get("event") == "dataset_source":
        return (f"dataset {metrics.get('label')}: "
                f"{metrics.get('rows_after_weight')} rows "
                f"(loaded {metrics.get('rows_loaded')}, weight "
                f"{metrics.get('weight')}) from {metrics.get('path')}")
    if metrics.get("event") == "dataset_total":
        return f"dataset total: {metrics.get('total_rows')} rows"
    if metrics.get("event") == "dataset_warning":
        return f"dataset warning: {metrics.get('message')}"
    parts = [f"step {metrics.get('step', '?')}",
             f"loss {metrics.get('loss', float('nan')):.4f}",
             f"lm {metrics.get('lm_loss', float('nan')):.4f}",
             f"jepa {metrics.get('jepa_loss', float('nan')):.4f}",
             f"lr {metrics.get('lr', 0):.2e}"]
    if "vram_gb" in metrics:
        parts.append(f"VRAM {metrics['vram_gb']:.2f} GB")
    return "  |  ".join(parts)


class TrainingController:
    """Owns the training thread; the GUI polls ``latest_metrics`` and
    drains ``events`` (dataset load reports etc.)."""

    def __init__(self) -> None:
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self.latest_metrics: dict = {}
        self.events: list[dict] = []
        self.error: Optional[str] = None
        self.finished = False

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _on_log(self, metrics: dict) -> None:
        if "step" in metrics:
            self.latest_metrics = metrics
        else:
            self.events.append(metrics)

    def start(self, settings: GuiSettings) -> list[str]:
        problems = settings.validate()
        if problems:
            return problems
        if self.running:
            return ["Training is already running."]
        self._stop.clear()
        self.error = None
        self.finished = False
        self.events = []

        def run() -> None:
            try:
                from .trainer import Trainer
                trainer = Trainer(
                    train_cfg=settings.to_train_config(),
                    on_log=self._on_log,
                    should_stop=self._stop.is_set)
                trainer.train()
            except Exception as exc:  # surfaced in the GUI, not swallowed
                self.error = f"{type(exc).__name__}: {exc}"
            finally:
                self.finished = True

        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()
        return []

    def stop(self) -> None:
        self._stop.set()


class ManifestDownloadController:
    """Threaded manifest-only source download; GUI polls ``status``
    and picks up ``downloaded_path`` once (then it is cleared)."""

    def __init__(self) -> None:
        self._thread: Optional[threading.Thread] = None
        self.status: str = ""
        self.downloaded_path: Optional[str] = None
        self.error: Optional[str] = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, source_id: str, manifest: Optional[dict] = None,
              cache_dir: Optional[str] = None, fetch=None) -> list[str]:
        if self.running:
            return ["A download is already running."]
        self.error = None
        self.status = f"Downloading {source_id} from Hugging Face..."

        def run() -> None:
            try:
                result = download_manifest_source(
                    source_id, cache_dir=cache_dir, manifest=manifest,
                    fetch=fetch)
                self.downloaded_path = result["path"]
                capped = " (capped)" if result["capped"] else ""
                self.status = (
                    f"Downloaded {result['rows']:,} rows{capped} from "
                    f"{source_id} -> {result['path']} "
                    "(added to your dataset files).")
            except Exception as exc:  # surfaced in the GUI
                self.error = str(exc)
                self.status = f"Download failed: {exc}"

        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()
        return []


def base_dataset_notice(discovery) -> str:
    """Prominent NonCommercial notice, shown when the base dataset is
    detected (empty string otherwise)."""
    return NC_NOTICE if getattr(discovery, "found", False) else ""


class CompletionController:
    """Threaded "Complete the dataset": downloads no-license/gated
    sources on this machine and merges one local unified file.
    GUI polls ``status`` and picks up ``completed_path`` once."""

    def __init__(self) -> None:
        self._thread: Optional[threading.Thread] = None
        self.status: str = ""
        self.completed_path: Optional[str] = None
        self.result: Optional[dict] = None
        self.error: Optional[str] = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, discovery, output_path: Optional[str] = None,
              cache_dir: Optional[str] = None, fetch=None) -> list[str]:
        if self.running:
            return ["Dataset completion is already running."]
        if not getattr(discovery, "found", False):
            return ["No bundled base dataset detected -- completion "
                    "merges into the base set, so install that first."]
        self.error = None
        self.status = ("Completing the dataset: downloading the "
                       "sources that cannot be redistributed directly "
                       "from Hugging Face...")

        def run() -> None:
            try:
                result = complete_local_dataset(
                    discovery, output_path=output_path,
                    cache_dir=cache_dir, fetch=fetch,
                    status=lambda msg: setattr(self, "status", msg))
                self.result = result
                self.completed_path = result["path"]
                failed = [x["id"] for x in result.get("sources", [])
                          if x.get("error")]
                self.status = (
                    f"Local unified dataset ready: "
                    f"{result['rows_total']:,} rows -> {result['path']} "
                    "(added to your dataset files; bundled base "
                    "unchecked so rows are not counted twice).")
                if failed:
                    self.status += (
                        " Could not download: " + ", ".join(failed)
                        + " (gated/no-license sources may need manual "
                        "download from huggingface.co).")
            except Exception as exc:  # surfaced in the GUI
                self.error = str(exc)
                self.status = f"Dataset completion failed: {exc}"

        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()
        return []


def main() -> None:  # pragma: no cover - requires a display
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    controller = TrainingController()
    downloader = ManifestDownloadController()
    completer = CompletionController()
    discovery = discover()          # startup auto-detection (no hashing)
    manifest_only = list_manifest_only_sources(discovery.manifest)

    root = tk.Tk()
    root.title("STANBEYOND Looped Chimera 1B - Trainer")
    root.geometry("780x980")

    dataset_var = tk.StringVar()
    output_var = tk.StringVar(value="checkpoints")
    loops_var = tk.IntVar(value=12)
    seq_var = tk.IntVar(value=2048)
    steps_var = tk.IntVar(value=10000)
    lr_var = tk.StringVar(value="0.0003")
    optimizer_var = tk.StringVar(value="galore")
    fused_var = tk.BooleanVar(value=False)
    rank_var = tk.IntVar(value=128)
    ckpt_var = tk.StringVar(value="cpu_offload")
    chunked_ce_var = tk.BooleanVar(value=True)
    liger_var = tk.BooleanVar(value=False)
    organs_var = tk.BooleanVar(value=True)
    executive_var = tk.BooleanVar(value=True)
    bm25_ring_var = tk.BooleanVar(value=True)
    plasticity_var = tk.BooleanVar(value=False)
    translator_var = tk.StringVar(value="off")
    media_var = tk.BooleanVar(value=False)
    media_stream_var = tk.BooleanVar(value=True)
    generation_var = tk.StringVar(value="autoregressive")
    consolidation_var = tk.BooleanVar(value=False)
    vram_var = tk.StringVar()
    use_base_var = tk.BooleanVar(value=discovery.found)
    exclude_nc_var = tk.BooleanVar(value=False)
    completion_status_var = tk.StringVar(
        value="The shipped bundle is the lawful subset. Complete the "
              "dataset downloads the no-license/gated sources directly "
              "from Hugging Face on this machine and merges one full "
              "local unified file.")
    base_status_var = tk.StringVar(value=discovery.summary_line())
    download_status_var = tk.StringVar(
        value="Manifest-only sources are not bundled; download one "
              "directly from Hugging Face (capped at 20,000 rows).")
    extra_paths: list[str] = []

    frame = ttk.Frame(root, padding=12)
    frame.pack(fill="both", expand=True)
    frame.columnconfigure(1, weight=1)
    row = 0

    # --- base dataset panel -------------------------------------------
    base_frame = ttk.LabelFrame(frame, text="Unified base dataset",
                                padding=8)
    base_frame.grid(row=row, column=0, columnspan=3, sticky="ew")
    row += 1
    ttk.Label(base_frame, textvariable=base_status_var,
              wraplength=720).grid(row=0, column=0, columnspan=3,
                                   sticky="w")
    if base_dataset_notice(discovery):
        ttk.Label(base_frame, text=base_dataset_notice(discovery),
                  wraplength=720,
                  font=("TkDefaultFont", 10, "bold")).grid(
                      row=1, column=0, columnspan=3, sticky="w",
                      pady=(4, 4))
    ttk.Checkbutton(base_frame, text="Use bundled base dataset",
                    variable=use_base_var).grid(row=2, column=0,
                                                sticky="w")
    ttk.Checkbutton(
        base_frame,
        text="Exclude NonCommercial rows (for commercial use)",
        variable=exclude_nc_var).grid(row=2, column=1, sticky="w")

    def on_verify_hashes() -> None:
        if not discovery.found:
            messagebox.showinfo("Trainer", "No base dataset detected.")
            return
        base_status_var.set("Verifying sha256 hashes (large files, "
                            "this can take a while)...")

        def run() -> None:
            results = verify_hashes(discovery)
            bad = [r for r in results if not r["ok"]]
            if bad:
                base_status_var.set(
                    "Hash check FAILED for: " + ", ".join(
                        f"{r['path']} ({r['error']})" for r in bad))
            else:
                base_status_var.set(
                    discovery.summary_line()
                    + f" [sha256 verified: {len(results)} files OK]")

        threading.Thread(target=run, daemon=True).start()

    ttk.Button(base_frame, text="Verify hashes",
               command=on_verify_hashes).grid(row=2, column=2,
                                              sticky="w")
    ttk.Label(base_frame, text="Optional manifest-only sources "
              "(direct from Hugging Face):").grid(
                  row=3, column=0, columnspan=3, sticky="w", pady=(6, 0))
    source_list = tk.Listbox(base_frame, height=4, width=72)
    for source in manifest_only:
        label = source.get("id", "?")
        if source.get("license"):
            label += f"  [{source['license']}]"
        source_list.insert("end", label)
    source_list.grid(row=4, column=0, columnspan=2, sticky="ew")

    def on_download() -> None:
        selection = source_list.curselection()
        if not selection:
            messagebox.showinfo("Trainer", "Select a source first.")
            return
        source_id = manifest_only[selection[0]].get("id", "")
        problems = downloader.start(source_id,
                                    manifest=discovery.manifest)
        if problems:
            messagebox.showerror("Trainer", "\n".join(problems))
        else:
            download_status_var.set(downloader.status)

    ttk.Button(base_frame, text="Download selected",
               command=on_download).grid(row=4, column=2, sticky="nw")
    ttk.Label(base_frame, textvariable=download_status_var,
              wraplength=720).grid(row=5, column=0, columnspan=3,
                                   sticky="w")

    def on_complete_dataset() -> None:
        problems = completer.start(discovery)
        if problems:
            messagebox.showerror("Trainer", "\n".join(problems))
        else:
            completion_status_var.set(completer.status)

    ttk.Button(base_frame, text="Complete the dataset",
               command=on_complete_dataset).grid(
                   row=6, column=0, sticky="w", pady=(6, 0))
    ttk.Label(base_frame, textvariable=completion_status_var,
              wraplength=720).grid(row=7, column=0, columnspan=3,
                                   sticky="w")

    # --- user datasets --------------------------------------------------
    ttk.Label(frame, text="Your dataset (optional):").grid(
        row=row, column=0, sticky="w")
    ttk.Entry(frame, textvariable=dataset_var, width=48).grid(
        row=row, column=1, sticky="ew")
    ttk.Button(frame, text="Browse...",
               command=lambda: dataset_var.set(
                   filedialog.askopenfilename(filetypes=DATASET_FILETYPES)
                   or dataset_var.get())).grid(row=row, column=2)
    row += 1

    ttk.Label(frame, text="Added dataset files:").grid(
        row=row, column=0, sticky="nw")
    extra_list = tk.Listbox(frame, height=3, width=60)
    extra_list.grid(row=row, column=1, sticky="ew")

    def refresh_extra_list() -> None:
        extra_list.delete(0, "end")
        for path in extra_paths:
            extra_list.insert("end", path)

    def on_add_datasets() -> None:
        for path in filedialog.askopenfilenames(
                filetypes=DATASET_FILETYPES):
            if path not in extra_paths:
                extra_paths.append(path)
        refresh_extra_list()

    def on_remove_dataset() -> None:
        for index in reversed(extra_list.curselection()):
            del extra_paths[index]
        refresh_extra_list()

    add_frame = ttk.Frame(frame)
    add_frame.grid(row=row, column=2, sticky="nw")
    ttk.Button(add_frame, text="Add dataset...",
               command=on_add_datasets).pack(fill="x")
    ttk.Button(add_frame, text="Remove selected",
               command=on_remove_dataset).pack(fill="x")
    row += 1

    ttk.Label(frame, text="Output folder:").grid(row=row, column=0,
                                                 sticky="w")
    ttk.Entry(frame, textvariable=output_var, width=48).grid(
        row=row, column=1, sticky="ew")
    row += 1

    ttk.Label(frame, text="Loop passes (train 8-16):").grid(
        row=row, column=0, sticky="w")
    ttk.Spinbox(frame, from_=8, to=32, textvariable=loops_var,
                width=8).grid(row=row, column=1, sticky="w")
    row += 1

    ttk.Label(frame, text="Context length:").grid(row=row, column=0,
                                                  sticky="w")
    ttk.Combobox(frame, textvariable=seq_var, state="readonly",
                 values=[1024, 2048, 3072, 4096], width=8).grid(
                     row=row, column=1, sticky="w")
    row += 1

    ttk.Label(frame, text="Max steps:").grid(row=row, column=0, sticky="w")
    ttk.Entry(frame, textvariable=steps_var, width=12).grid(
        row=row, column=1, sticky="w")
    row += 1

    ttk.Label(frame, text="Learning rate:").grid(row=row, column=0,
                                                sticky="w")
    ttk.Entry(frame, textvariable=lr_var, width=12).grid(
        row=row, column=1, sticky="w")
    row += 1

    ttk.Label(frame, text="Optimizer:").grid(row=row, column=0, sticky="w")
    ttk.Combobox(frame, textvariable=optimizer_var, state="readonly",
                 values=list(OPTIMIZER_STRATEGIES), width=14).grid(
                     row=row, column=1, sticky="w")
    ttk.Checkbutton(
        frame, text="LOMO fused-backward (free grads in backward)",
        variable=fused_var).grid(row=row, column=2, sticky="w")
    row += 1

    ttk.Label(frame, text="Low-rank rank (galore/apollo):").grid(
        row=row, column=0, sticky="w")
    ttk.Combobox(frame, textvariable=rank_var, state="readonly",
                 values=[64, 128, 256], width=8).grid(
                     row=row, column=1, sticky="w")
    row += 1

    ttk.Label(frame, text="Activation checkpoints:").grid(
        row=row, column=0, sticky="w")
    ttk.Combobox(frame, textvariable=ckpt_var, state="readonly",
                 values=list(ACTIVATION_CHECKPOINT_MODES), width=14).grid(
                     row=row, column=1, sticky="w")
    ttk.Checkbutton(frame, text="Chunked cross-entropy",
                    variable=chunked_ce_var).grid(row=row, column=2,
                                                  sticky="w")
    row += 1
    ttk.Checkbutton(
        frame, text="Liger-Kernel fused CE (optional, Linux/Triton)",
        variable=liger_var).grid(row=row, column=1, sticky="w")
    row += 1
    ttk.Label(frame, text="Internal Pseudo-AI organs:").grid(
        row=row, column=0, sticky="w")
    ttk.Checkbutton(frame, text="Organs in-graph (not tools)",
                    variable=organs_var).grid(row=row, column=1,
                                              sticky="w")
    ttk.Checkbutton(frame, text="CentralExecutive exact recall",
                    variable=executive_var).grid(row=row, column=2,
                                                 sticky="w")
    row += 1
    ttk.Checkbutton(frame, text="BM25 injection into KV ring",
                    variable=bm25_ring_var).grid(row=row, column=1,
                                                 sticky="w")
    ttk.Checkbutton(
        frame, text="Live Local Plasticity (FF-SuLoRA + 3-Factor Hebbian)",
        variable=plasticity_var).grid(row=row, column=2, sticky="w")
    row += 1
    ttk.Label(frame, text="Translator (code-safe):").grid(
        row=row, column=0, sticky="w")
    ttk.Combobox(frame, textvariable=translator_var, state="readonly",
                 values=["off", "passthrough", "offline", "web"],
                 width=14).grid(row=row, column=1, sticky="w")
    ttk.Label(frame, text="Identity: identity/Soul.md, Memory.md, "
                          "Personality.md (editable)").grid(
        row=row, column=2, sticky="w")
    row += 1
    ttk.Checkbutton(frame, text="Media diffusion render panel",
                    variable=media_var).grid(row=row, column=1,
                                             sticky="w")
    ttk.Checkbutton(frame, text="Stream frames direct to disk (mp4)",
                    variable=media_stream_var).grid(
                        row=row, column=2, sticky="w")
    row += 1
    ttk.Label(frame, text="Generation mode:").grid(
        row=row, column=0, sticky="w")
    ttk.Combobox(frame, textvariable=generation_var, state="readonly",
                 values=["autoregressive", "block_diffusion",
                         "ar_diffusion_repair"], width=20).grid(
                             row=row, column=1, sticky="w")
    ttk.Checkbutton(frame, text="Live consolidation",
                    variable=consolidation_var).grid(
                        row=row, column=2, sticky="w")
    row += 1

    def current_settings() -> GuiSettings:
        try:
            lr = float(lr_var.get())
        except ValueError:
            lr = 3e-4
        return GuiSettings(
            dataset_path=dataset_var.get(), output_dir=output_var.get(),
            use_base_dataset=bool(use_base_var.get()),
            base_dataset_available=discovery.found,
            base_dataset_status=discovery.summary_line(),
            extra_dataset_paths=list(extra_paths),
            exclude_noncommercial=bool(exclude_nc_var.get()),
            loop_passes=int(loops_var.get()), seq_len=int(seq_var.get()),
            max_steps=int(steps_var.get()), learning_rate=lr,
            optimizer=optimizer_var.get(),
            fused_backward=bool(fused_var.get()),
            low_rank_rank=int(rank_var.get()),
            activation_checkpoint=ckpt_var.get(),
            use_chunked_ce=bool(chunked_ce_var.get()),
            use_liger=bool(liger_var.get()),
            internal_pseudo=bool(organs_var.get()),
            central_executive=bool(executive_var.get()),
            bm25_ring_injection=bool(bm25_ring_var.get()),
            translator_mode=translator_var.get(),
            live_plasticity=bool(plasticity_var.get()),
            media_render=bool(media_var.get()),
            media_stream_to_disk=bool(media_stream_var.get()),
            generation_mode=generation_var.get(),
            live_consolidation=bool(consolidation_var.get()))

    def refresh_vram(*_args) -> None:
        vram_var.set(current_settings().vram_estimate_text())

    ttk.Label(frame, textvariable=vram_var, wraplength=720).grid(
        row=row, column=0, columnspan=3, sticky="w", pady=4)
    row += 1
    for var in (optimizer_var, fused_var, rank_var, ckpt_var, seq_var,
                loops_var):
        var.trace_add("write", refresh_vram)
    refresh_vram()

    status = tk.StringVar(value="Idle. No trained weights ship with this "
                                "repo -- training creates them.")
    button_row = row
    row += 1
    ttk.Label(frame, textvariable=status, wraplength=720).grid(
        row=row, column=0, columnspan=3, sticky="w", pady=8)
    row += 1

    log = tk.Text(frame, height=9, width=88, state="disabled")
    log.grid(row=row, column=0, columnspan=3, sticky="ew")

    def append_log(line: str) -> None:
        log.configure(state="normal")
        log.insert("end", line + "\n")
        log.see("end")
        log.configure(state="disabled")

    def on_start() -> None:
        try:
            lr = float(lr_var.get())
        except ValueError:
            messagebox.showerror("Trainer", "Learning rate is not a number.")
            return
        settings = current_settings()
        settings.learning_rate = lr
        problems = controller.start(settings)
        if problems:
            messagebox.showerror("Trainer", "\n".join(problems))
        else:
            status.set("Training...")
            append_log("Training started.")

    ttk.Button(frame, text="Start training", command=on_start).grid(
        row=button_row, column=1, sticky="w", pady=6)
    ttk.Button(frame, text="Stop",
               command=lambda: (controller.stop(),
                                status.set("Stopping after this step..."))
               ).grid(row=button_row, column=2, sticky="w", pady=6)

    last_step = [0]

    def poll() -> None:
        while controller.events:
            append_log(format_metrics(controller.events.pop(0)))
        metrics = controller.latest_metrics
        if metrics and metrics.get("step") != last_step[0]:
            last_step[0] = metrics.get("step")
            status.set(format_metrics(metrics))
            append_log(format_metrics(metrics))
        if downloader.downloaded_path:
            path = downloader.downloaded_path
            downloader.downloaded_path = None
            if path not in extra_paths:
                extra_paths.append(path)
                refresh_extra_list()
            download_status_var.set(downloader.status)
        elif downloader.status:
            download_status_var.set(downloader.status)
        if completer.completed_path:
            path = completer.completed_path
            completer.completed_path = None
            if path not in extra_paths:
                extra_paths.append(path)
                refresh_extra_list()
            # Completed file already contains the bundled rows.
            use_base_var.set(False)
            completion_status_var.set(completer.status)
        elif completer.status:
            completion_status_var.set(completer.status)
        if controller.error:
            status.set(f"Error: {controller.error}")
            controller.error = None
        elif controller.finished and not controller.running:
            status.set("Finished. Checkpoint saved in the output folder.")
            controller.finished = False
        root.after(500, poll)

    poll()
    root.mainloop()


if __name__ == "__main__":
    main()


def render_media_panel(settings: GuiSettings, chimera_hidden,
                       output_dir: str = "renders") -> dict:
    """In-app GUI media integration: lazy-load MediaDiT, render with
    ToMe/cache, stream frames direct-to-disk, unload after."""
    if not settings.media_render:
        return {"rendered": False, "reason": "media_render disabled"}
    from .media_dit import MediaDiT
    from .media_diffusion import LazyMediaDiffusion, MediaTrainingPlan
    _lazy = LazyMediaDiffusion(); _lazy.load()
    _plan = MediaTrainingPlan()
    model = MediaDiT()
    frames = model.sample(
        chimera_hidden, stream_dir=output_dir
        if settings.media_stream_to_disk else None)
    del model  # lazy unload, weights back to RAM/disk
    return {"rendered": True, "frames_shape": tuple(frames.shape),
            "output_dir": output_dir}
