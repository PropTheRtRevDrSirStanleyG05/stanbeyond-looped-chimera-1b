"""Windows training GUI (Tkinter, standard library only).

No terminal required: dataset picker, loop count, context length,
start/stop, live loss/VRAM display.  Importing this module never requires a
display -- tkinter is imported inside ``main()`` and the controller logic
(validation, metric formatting) is pure Python and unit-tested headless.

Run:  python -m chimera1b.trainer_gui
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import Optional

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
        return problems

    def to_train_config(self) -> TrainConfig:
        return TrainConfig(
            dataset_path=self.dataset_path, output_dir=self.output_dir,
            seq_len=self.seq_len, micro_batch=self.micro_batch,
            grad_accum=self.grad_accum, loop_passes=self.loop_passes,
            learning_rate=self.learning_rate, max_steps=self.max_steps)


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
    root.geometry("640x480")

    dataset_var = tk.StringVar()
    output_var = tk.StringVar(value="checkpoints")
    loops_var = tk.IntVar(value=12)
    seq_var = tk.IntVar(value=2048)
    steps_var = tk.IntVar(value=10000)
    lr_var = tk.StringVar(value="0.0003")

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

    status = tk.StringVar(value="Idle. No trained weights ship with this "
                                "repo -- training creates them.")
    ttk.Label(frame, textvariable=status, wraplength=600).grid(
        row=7, column=0, columnspan=3, sticky="w", pady=8)

    log = tk.Text(frame, height=12, width=76, state="disabled")
    log.grid(row=8, column=0, columnspan=3, sticky="ew")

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
        settings = GuiSettings(
            dataset_path=dataset_var.get(), output_dir=output_var.get(),
            loop_passes=int(loops_var.get()), seq_len=int(seq_var.get()),
            max_steps=int(steps_var.get()), learning_rate=lr)
        problems = controller.start(settings)
        if problems:
            messagebox.showerror("Trainer", "\n".join(problems))
        else:
            status.set("Training...")
            append_log("Training started.")

    ttk.Button(frame, text="Start training", command=on_start).grid(
        row=6, column=1, sticky="w", pady=6)
    ttk.Button(frame, text="Stop",
               command=lambda: (controller.stop(),
                                status.set("Stopping after this step..."))
               ).grid(row=6, column=2, sticky="w", pady=6)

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
