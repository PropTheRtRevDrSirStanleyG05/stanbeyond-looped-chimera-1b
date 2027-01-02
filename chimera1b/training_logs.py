"""Excruciatingly detailed exportable training logs.

Every run writes JSONL (one event/line) + a summary JSON you can
hand back for diagnosis: config, hardware, per-step loss/LR/grad
norm/throughput/VRAM, phase changes, anomalies (NaN/spike/stall),
checkpoint events, errors with tracebacks.  Media training logs
the same plus stage, bucket, cache/ToMe stats."""
from __future__ import annotations

import json
import os
import platform
import time
import traceback


class TrainingLogger:
    def __init__(self, directory: str, run_name: str = "run",
                 kind: str = "main"):
        self.directory = directory
        os.makedirs(directory, exist_ok=True)
        self.path = os.path.join(
            directory, f"{run_name}-{kind}-training-log.jsonl")
        self.summary_path = os.path.join(
            directory, f"{run_name}-{kind}-training-summary.json")
        self.kind = kind
        self.started = time.time()
        self.events = 0
        self.anomalies: list[dict] = []
        self._fh = open(self.path, "a", buffering=1)
        self.log("run_start", kind=kind, python=platform.python_version(),
                 platform=platform.platform(),
                 cpu_count=os.cpu_count())

    def log(self, event: str, **fields):
        record = {"ts": time.time(), "elapsed_s": time.time() - self.started,
                  "event": event, **fields}
        self._fh.write(json.dumps(record, default=str) + "\n")
        self.events += 1
        return record

    def config(self, cfg: dict):
        self.log("config", config=cfg)

    def hardware(self):
        info = {}
        try:
            import torch
            info["torch"] = torch.__version__
            info["cuda"] = torch.cuda.is_available()
            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                info["gpu"] = props.name
                info["vram_gb"] = props.total_memory / 1e9
                info["capability"] = [props.major, props.minor]
        except Exception as exc:
            info["torch_error"] = str(exc)
        self.log("hardware", **info)
        return info

    def step(self, step: int, **metrics):
        self.log("step", step=step, **metrics)
        loss = metrics.get("loss")
        if loss is not None and (loss != loss or loss == float("inf")):
            self.anomaly("nan_or_inf_loss", step=step, loss=str(loss))

    def anomaly(self, kind: str, **fields):
        entry = {"kind": kind, **fields}
        self.anomalies.append(entry)
        self.log("anomaly", **entry)

    def error(self, exc: BaseException):
        self.log("error", error=str(exc),
                 traceback="".join(traceback.format_exception(exc)))

    def finish(self, **final) -> dict:
        summary = {"kind": self.kind, "events": self.events,
                   "duration_s": time.time() - self.started,
                   "anomalies": self.anomalies, "log_path": self.path,
                   **final}
        self.log("run_finish", **final)
        with open(self.summary_path, "w") as fh:
            json.dump(summary, fh, indent=2, default=str)
        self._fh.close()
        return summary


def analyze_log(path: str) -> dict:
    """Diagnose a handed-back log: loss trend, spikes, stalls,
    anomalies, suggested training improvements."""
    steps, anomalies, events = [], [], 0
    with open(path) as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except Exception:
                continue
            events += 1
            if rec.get("event") == "step" and "loss" in rec:
                steps.append(rec)
            if rec.get("event") == "anomaly":
                anomalies.append(rec)
    suggestions = []
    losses = [s["loss"] for s in steps
              if isinstance(s["loss"], (int, float))]
    if len(losses) >= 10:
        first = sum(losses[:5]) / 5
        last = sum(losses[-5:]) / 5
        if last > first * 0.95:
            suggestions.append(
                "Loss barely moved: raise LR or check data/labels.")
        spikes = sum(1 for a, b in zip(losses, losses[1:])
                      if b > a * 2)
        if spikes:
            suggestions.append(
                f"{spikes} loss spikes: lower LR / tighter grad clip.")
    if anomalies:
        suggestions.append(f"{len(anomalies)} anomalies logged; "
                           "see anomaly events.")
    return {"events": events, "steps": len(steps),
            "first_loss": losses[0] if losses else None,
            "last_loss": losses[-1] if losses else None,
            "anomalies": anomalies, "suggestions": suggestions}


__all__ = ["TrainingLogger", "analyze_log"]
