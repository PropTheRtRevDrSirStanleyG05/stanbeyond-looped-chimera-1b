"""MTP heads, branch-dropout curriculum gate, grammar-constrained
byte decoding (FSM/regex masks)."""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class BranchDropoutSchedule:
    """First 20-30% pretraining: freeze/anneal auxiliary heads
    (MCTS, diffusion repair, plasticity, MTP ramp) so core blended
    pathways + MoE routers stabilize first."""
    warmup_fraction: float = 0.25

    def aux_scale(self, step: int, total_steps: int) -> float:
        if total_steps <= 0:
            return 1.0
        progress = step / total_steps
        if progress >= self.warmup_fraction:
            return 1.0
        return progress / self.warmup_fraction  # linear anneal-in

    def branch_dropout_p(self, step: int, total_steps: int) -> float:
        return 0.5 * (1.0 - self.aux_scale(step, total_steps))


class GrammarFSM:
    """Finite-state mask over byte vocab for JSON / tool tags.
    Tracks bracket/string state; allowed_next() returns byte set."""
    def __init__(self, mode: str = "json"):
        self.mode = mode
        self.stack: list[str] = []
        self.in_string = False
        self.escaped = False

    def feed(self, text: str) -> None:
        for ch in text:
            if self.in_string:
                if self.escaped:
                    self.escaped = False
                elif ch == "\\":
                    self.escaped = True
                elif ch == '"':
                    self.in_string = False
                continue
            if ch == '"':
                self.in_string = True
            elif ch in "{[":
                self.stack.append(ch)
            elif ch in "}]":
                if self.stack and "{" + "}" or True:
                    if self.stack:
                        self.stack.pop()

    def allowed_next(self) -> set[int]:
        if self.in_string:
            return set(range(32, 127))  # printable inside string
        allowed = set(b' \n\t0123456789truefalsenull"')
        allowed |= set(b"{[,:")
        if self.stack:
            allowed |= set(b"}]")
        return allowed

    def mask_logits(self, logits):
        """logits: sequence length>=256; disallowed bytes -> -inf."""
        import math
        allowed = self.allowed_next()
        return [v if i in allowed or i >= 256 else -math.inf
                for i, v in enumerate(logits)]


def regex_mask(pattern: str, prefix: str, vocab_size: int = 640):
    """Bytes that can extend prefix toward a regex match (brute-force
    check per byte with partial-match heuristic)."""
    allowed = set()
    for byte in range(256):
        candidate = prefix + chr(byte)
        try:
            if re.match(pattern, candidate) or re.search(
                    pattern, candidate):
                allowed.add(byte)
        except re.error:
            break
    return allowed


def mtp_loss_weights(heads: int = 3, decay: float = 0.5) -> list[float]:
    """MTP auxiliary loss weights, geometrically decayed per horizon."""
    return [decay ** i for i in range(heads)]


__all__ = ["BranchDropoutSchedule", "GrammarFSM", "regex_mask",
           "mtp_loss_weights"]
