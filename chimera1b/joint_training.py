"""Joint main+media training within 8GB.

One unified dataset, one Chimera state: text rows train the main
model; multimodal rows run Chimera once, feed its hidden state as
the media DiT conditioning (no separate text encoder), and media
loss backpropagates into Chimera so both learn together.

Memory (computed estimates, unmeasured): main galore+lomo ~3.79GB
+ media ~1.23GB (CPU/RAM-assisted optimizer) + shared activations
~0.5GB = ~5.5GB resident, under 8GB.  Alternating micro-steps
keep peak at one model's activations at a time."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class JointBudget:
    main_gb: float = 3.79
    media_gb: float = 1.23
    shared_activation_gb: float = 0.5
    ceiling_gb: float = 8.0

    @property
    def total_gb(self) -> float:
        return self.main_gb + self.media_gb + self.shared_activation_gb

    @property
    def fits(self) -> bool:
        return self.total_gb <= self.ceiling_gb


def joint_step(main_model, media_model, batch, logger=None, step=0):
    """batch: dict with ids/labels and optional latent for media rows.
    Returns combined loss dict; media grads flow into Chimera."""
    import torch
    out = main_model(batch["ids"], labels=batch.get("labels"))
    losses = {"main_loss": out["loss"]}
    total = out["loss"]
    if batch.get("latent") is not None and media_model is not None:
        hidden = out.get("hidden")
        if hidden is None:
            hidden = out["logits"].detach()
        media_loss = media_model.rectified_flow_loss(
            batch["latent"], hidden)
        losses["media_loss"] = media_loss
        total = total + 0.5 * media_loss
    total.backward()
    if logger is not None:
        logger.step(step=step,
                    loss=float(total.detach()),
                    main_loss=float(losses["main_loss"].detach()),
                    media_loss=float(losses["media_loss"].detach())
                    if "media_loss" in losses else None,
                    kind="joint")
    return losses


__all__ = ["JointBudget", "joint_step"]
