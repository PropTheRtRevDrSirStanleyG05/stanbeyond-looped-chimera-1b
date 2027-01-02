"""Live consolidation bridge: Recurrent State Matrix (dynamic fast
weights) -> backbone (static slow weights), live.

NOT raw direct overwrites.  Verifier-gated wake-sleep
micro-consolidation at end of turn after a verified win only:
1. SuLoRA->slow folding: damped fraction eta=1e-4..1e-3 of accumulated
   low-rank updates folded into routed MoE experts, fast buffer decayed.
2. TITANS surprise-triggered LOMO micro-step on verified trace.
3. EMA state distillation with cosine-similarity gate.
Safeguards: anchor trust region ||W-W0||_F <= eps with rollback
snapshot, shared expert + embeddings frozen, routed experts/SuLoRA
only, explicit toggle (off for untrusted chats).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np


@dataclass
class ConsolidationConfig:
    enabled: bool = False          # toggle, off by default
    eta: float = 1e-3              # folding fraction 1e-4..1e-3
    trust_epsilon: float = 0.05    # max cumulative ||W-W0||_F / ||W0||_F
    cosine_gate: float = 0.9
    surprise_threshold: float = 2.0
    fast_decay: float = 0.5

    def __post_init__(self):
        assert 1e-4 <= self.eta <= 1e-2


class ConsolidationBridge:
    def __init__(self, config: ConsolidationConfig | None = None):
        self.config = config or ConsolidationConfig()
        self._anchor_hash: dict[str, str] = {}
        self._anchor_norm: dict[str, float] = {}
        self._snapshot: dict[str, np.ndarray] = {}
        self._ema: dict[str, np.ndarray] = {}
        self.events: list[dict] = []
        self._slow_copies: dict = {}

    @staticmethod
    def _hash(w: np.ndarray) -> str:
        return hashlib.sha256(np.ascontiguousarray(w).tobytes()).hexdigest()

    def register_anchor(self, name: str, weight) -> None:
        w = np.asarray(weight, dtype=np.float64)
        self._snapshot[name] = w.copy()
        self._anchor_norm[name] = float(np.linalg.norm(w)) or 1.0
        self._anchor_hash[name] = self._hash(w)

    def _within_trust(self, name: str, candidate: np.ndarray) -> bool:
        anchor = self._snapshot.get(name)
        if anchor is None:
            return True
        drift = np.linalg.norm(candidate - anchor) / self._anchor_norm[name]
        return drift <= self.config.trust_epsilon

    def fold_sulora(self, name: str, slow_weight, adapter_a, adapter_b,
                    *, verified: bool) -> tuple[np.ndarray, dict]:
        """Fold eta * (B@A) into slow weight; verifier-gated."""
        w = np.asarray(slow_weight, dtype=np.float64)
        if not self.config.enabled:
            return w, {"applied": False, "reason": "toggle off"}
        if not verified:
            return w, {"applied": False, "reason": "unverified"}
        if "shared_expert" in name or "embedding" in name:
            return w, {"applied": False, "reason": "frozen component"}
        delta = np.asarray(adapter_b, dtype=np.float64) @ \
            np.asarray(adapter_a, dtype=np.float64)
        candidate = w + self.config.eta * delta
        if not self._within_trust(name, candidate):
            self.events.append({"name": name, "action": "trust_reject"})
            return w, {"applied": False, "reason": "trust region"}
        self.events.append({"name": name, "action": "fold",
                            "eta": self.config.eta})
        return candidate, {"applied": True, "eta": self.config.eta,
                           "fast_decay": self.config.fast_decay}

    def surprise_trigger(self, surprise: float, verified: bool) -> bool:
        return bool(self.config.enabled and verified
                    and surprise >= self.config.surprise_threshold)

    def ema_distill(self, name: str, slow_weight, fast_projection,
                    *, verified: bool, momentum: float = 0.999):
        w = np.asarray(slow_weight, dtype=np.float64)
        fast = np.asarray(fast_projection, dtype=np.float64)
        ema = self._ema.get(name, w.copy())
        ema = momentum * ema + (1 - momentum) * fast
        self._ema[name] = ema
        if not (self.config.enabled and verified):
            return w, {"applied": False, "reason": "gate closed"}
        denom = (np.linalg.norm(w) * np.linalg.norm(ema)) or 1.0
        cosine = float(np.sum(w * ema) / denom)
        if cosine < self.config.cosine_gate:
            return w, {"applied": False, "reason": "cosine gate",
                       "cosine": cosine}
        candidate = w + self.config.eta * (ema - w)
        if not self._within_trust(name, candidate):
            return w, {"applied": False, "reason": "trust region"}
        return candidate, {"applied": True, "cosine": cosine}

    def rollback(self, name: str):
        snap = self._snapshot.get(name)
        return None if snap is None else snap.copy()


__all__ = ["ConsolidationConfig", "ConsolidationBridge"]
