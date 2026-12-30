"""Windows training GUI (Tkinter, standard library only).

No terminal required: dataset picker, loop count, context length,
optimizer dropdown (adamw8bit / galore / apollo / lomo) + "LOMO
fused-backward" checkbox (orthogonal execution axis -- galore+lomo is
the lowest-VRAM Adam combo), low-rank rank, activation-checkpoint mode
dropdown, chunked-CE/Liger checkboxes, live estimated-resident-VRAM
display that updates with selections, start/stop, live loss/VRAM.
Importing this module never requires a display -- tkinter is imported
inside ``main()`` and the controller logic (validation, metric
formatting, VRAM estimate) is pure Python and unit-tested headless.

Run:  python -m chimera1b.trainer_gui
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import Optional

from .optimizers import ACTIVATION_CHECKPOINT_MODES, OPTIMIZER_STRATEGIES
from .trainer import TrainConfig


@dataclass
class GuiSettings:
    dataset_path: str = ""
    output_dir: str = "checkpoints"
    loop_passes: int = 12
    seq_len: int = 2048
    max_steps: int = 10000
    learning_rate: float = 3e-4
    micro_batch: int = 1
    grad_accum: int = 16
    optimizer: str = "galore"
    fused_backward: bool = False   # LOMO fused-backward checkbox
    low_rank_rank: int = 128
    activation_checkpoint: str = "cpu_offload"
    use_chunked_ce: bool = True
    use_liger: bool = False

    def validate(self) -> list[str]:
        """Human-readable problems; empty list means ready to train."""
        problems = []
        if not self.dataset_path:
            problems.append("Pick a dataset (.jsonl) first.")
        elif not os.path.isfile(self.dataset_path):
            problems.append(f"Dataset not found: {self.dataset_path}")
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
            seq_len=self.seq_len, micro_batch=self.micro_batch,
            grad_accum=self.grad_accum, loop_passes=self.loop_passes,
            learning_rate=self.learning_rate, max_steps=self.max_steps,
            optimizer=self.optimizer,
            fused_backward=self.fused_backward,
            low_rank_rank=self.low_rank_rank,
            activation_checkpoint=self.activation_checkpoint,
            use_chunked_ce=self.use_chunked_ce,
            use_liger=self.use_liger)


def format_metrics(metrics: dict) -> str:
    parts = [f"step {metrics.get('step', '?')}",
             f"loss {metrics.get('loss', float('nan')):.4f}",
             f"lm {metrics.get('lm_loss', float('nan')):.4f}",
             f"jepa {metrics.get('jepa_loss', float('nan')):.4f}",
             f"lr {metrics.get('lr', 0):.2e}"]
    if "vram_gb" in metrics:
        parts.append(f"VRAM {metrics['vram_gb']:.2f} GB")
    return "  |  ".join(parts)


class TrainingController:
    """Owns the training thread; the GUI polls ``latest_metrics``."""

    def __init__(self) -> None:
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self.latest_metrics: dict = {}
        self.error: Optional[str] = None
        self.finished = False

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, settings: GuiSettings) -> list[str]:
        problems = settings.validate()
        if problems:
            return problems
        if self.running:
            return ["Training is already running."]
        self._stop.clear()
        self.error = None
        self.finished = False

        def run() -> None:
            try:
                from .trainer import Trainer
                trainer = Trainer(
                    train_cfg=settings.to_train_config(),
                    on_log=lambda m: setattr(self, "latest_metrics", m),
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


def main() -> None:  # pragma: no cover - requires a display
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    controller = TrainingController()
    root = tk.Tk()
    root.title("STANBEYOND Looped Chimera 1B - Trainer")
    root.geometry("680x640")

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
    vram_var = tk.StringVar()

    def current_settings() -> GuiSettings:
        try:
            lr = float(lr_var.get())
        except ValueError:
            lr = 3e-4
        return GuiSettings(
            dataset_path=dataset_var.get(), output_dir=output_var.get(),
            loop_passes=int(loops_var.get()), seq_len=int(seq_var.get()),
            max_steps=int(steps_var.get()), learning_rate=lr,
            optimizer=optimizer_var.get(),
            fused_backward=bool(fused_var.get()),
            low_rank_rank=int(rank_var.get()),
            activation_checkpoint=ckpt_var.get(),
            use_chunked_ce=bool(chunked_ce_var.get()),
            use_liger=bool(liger_var.get()))

    def refresh_vram(*_args) -> None:
        vram_var.set(current_settings().vram_estimate_text())

    frame = ttk.Frame(root, padding=12)
    frame.pack(fill="both", expand=True)

    ttk.Label(frame, text="Dataset (.jsonl):").grid(
        row=0, column=0, sticky="w")
    ttk.Entry(frame, textvariable=dataset_var, width=48).grid(
        row=0, column=1, sticky="ew")
    ttk.Button(frame, text="Browse...",
               command=lambda: dataset_var.set(
                   filedialog.askopenfilename(
                       filetypes=[("JSONL", "*.jsonl"), ("All", "*.*")])
                   or dataset_var.get())).grid(row=0, column=2)

    ttk.Label(frame, text="Output folder:").grid(row=1, column=0, sticky="w")
    ttk.Entry(frame, textvariable=output_var, width=48).grid(
        row=1, column=1, sticky="ew")

    ttk.Label(frame, text="Loop passes (train 8-16):").grid(
        row=2, column=0, sticky="w")
    ttk.Spinbox(frame, from_=8, to=32, textvariable=loops_var,
                width=8).grid(row=2, column=1, sticky="w")

    ttk.Label(frame, text="Context length:").grid(row=3, column=0, sticky="w")
    ttk.Combobox(frame, textvariable=seq_var, state="readonly",
                 values=[1024, 2048, 3072, 4096], width=8).grid(
                     row=3, column=1, sticky="w")

    ttk.Label(frame, text="Max steps:").grid(row=4, column=0, sticky="w")
    ttk.Entry(frame, textvariable=steps_var, width=12).grid(
        row=4, column=1, sticky="w")

    ttk.Label(frame, text="Learning rate:").grid(row=5, column=0, sticky="w")
    ttk.Entry(frame, textvariable=lr_var, width=12).grid(
        row=5, column=1, sticky="w")

    ttk.Label(frame, text="Optimizer:").grid(
        row=6, column=0, sticky="w")
    ttk.Combobox(frame, textvariable=optimizer_var, state="readonly",
                 values=list(OPTIMIZER_STRATEGIES), width=14).grid(
                     row=6, column=1, sticky="w")
    ttk.Checkbutton(
        frame, text="LOMO fused-backward (free grads in backward)",
        variable=fused_var).grid(row=6, column=2, sticky="w")

    ttk.Label(frame, text="Low-rank rank (galore/apollo):").grid(
        row=7, column=0, sticky="w")
    ttk.Combobox(frame, textvariable=rank_var, state="readonly",
                 values=[64, 128, 256], width=8).grid(
                     row=7, column=1, sticky="w")

    ttk.Label(frame, text="Activation checkpoints:").grid(
        row=8, column=0, sticky="w")
    ttk.Combobox(frame, textvariable=ckpt_var, state="readonly",
                 values=list(ACTIVATION_CHECKPOINT_MODES), width=14).grid(
                     row=8, column=1, sticky="w")
    ttk.Checkbutton(frame, text="Chunked cross-entropy",
                    variable=chunked_ce_var).grid(
                        row=8, column=2, sticky="w")
    ttk.Checkbutton(
        frame, text="Liger-Kernel fused CE (optional, Linux/Triton)",
        variable=liger_var).grid(row=9, column=1, sticky="w")

    ttk.Label(frame, textvariable=vram_var, wraplength=640).grid(
        row=10, column=0, columnspan=3, sticky="w", pady=4)
    for var in (optimizer_var, fused_var, rank_var, ckpt_var, seq_var,
                loops_var):
        var.trace_add("write", refresh_vram)
    refresh_vram()

    status = tk.StringVar(value="Idle. No trained weights ship with this "
                                "repo -- training creates them.")
    ttk.Label(frame, textvariable=status, wraplength=640).grid(
        row=12, column=0, columnspan=3, sticky="w", pady=8)

    log = tk.Text(frame, height=10, width=80, state="disabled")
    log.grid(row=13, column=0, columnspan=3, sticky="ew")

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
        row=11, column=1, sticky="w", pady=6)
    ttk.Button(frame, text="Stop",
               command=lambda: (controller.stop(),
                                status.set("Stopping after this step..."))
               ).grid(row=11, column=2, sticky="w", pady=6)

    last_step = [0]

    def poll() -> None:
        metrics = controller.latest_metrics
        if metrics and metrics.get("step") != last_step[0]:
            last_step[0] = metrics.get("step")
            status.set(format_metrics(metrics))
            append_log(format_metrics(metrics))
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
