"""Latent world-model rollouts / neural latent simulators, trained
into the weights (JEPA extension).

Action-conditioned state-transition head predicts s_{t+1} from
(s_t, action) in latent space; k-step rollouts run inside the loop
without decoding to bytes.  Fast/fuzzy: never trusted for exact
values (addresses, arithmetic carries) -- deterministic simulators
and verified <sim> traces own exact transitions.  <tree_sim> MCTS
searches over <calc>/<solve> branches with verifier rewards.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import numpy as np


class LatentWorldModel:
    """NumPy reference transition model (torch head in model.py mirrors
    this: JEPA predictor + action projection, shared weights)."""

    def __init__(self, dim: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.dim = dim
        self.transition = rng.normal(
            scale=1 / math.sqrt(dim), size=(dim, dim)).astype(np.float64)
        self.action_proj = rng.normal(
            scale=1 / math.sqrt(dim), size=(dim, dim)).astype(np.float64)

    def step(self, state, action=None):
        s = np.asarray(state, dtype=np.float64)
        nxt = np.tanh(s @ self.transition.T)
        if action is not None:
            nxt = nxt + np.tanh(
                np.asarray(action, dtype=np.float64) @ self.action_proj.T)
        return nxt

    def rollout(self, state, actions) -> list[np.ndarray]:
        """k-step latent rollout, no byte decoding."""
        states, current = [], np.asarray(state, dtype=np.float64)
        for action in actions:
            current = self.step(current, action)
            states.append(current.copy())
        return states

    def train_step(self, state, action, target, lr: float = 1e-3):
        """One gradient step toward EMA-target latent (JEPA style)."""
        s = np.asarray(state, dtype=np.float64)
        t = np.asarray(target, dtype=np.float64)
        pred = self.step(s, action)
        err = pred - t
        grad = np.outer(err * (1 - np.tanh(s @ self.transition.T) ** 2), s)
        self.transition -= lr * grad
        return float(np.mean(err ** 2))


@dataclass
class TreeNode:
    action: str
    visits: int = 0
    value: float = 0.0
    children: dict = field(default_factory=dict)

    @property
    def mean(self) -> float:
        return self.value / self.visits if self.visits else 0.0


def tree_sim(actions, reward_fn, simulations: int = 64,
             exploration: float = 1.4, seed: int = 0):
    """<tree_sim> MCTS (UCB) over candidate <calc>/<solve> branches.
    reward_fn(action) -> deterministic verifier reward."""
    rng = random.Random(seed)
    root = TreeNode("root")
    for action in actions:
        root.children[action] = TreeNode(action)
    for _ in range(simulations):
        total = max(1, root.visits)
        node = max(root.children.values(), key=lambda n: (
            n.mean + exploration * math.sqrt(
                math.log(total + 1) / (n.visits + 1))
            + rng.random() * 1e-9))
        reward = float(reward_fn(node.action))
        node.visits += 1
        node.value += reward
        root.visits += 1
        root.value += reward
    best = max(root.children.values(), key=lambda n: n.mean)
    return best.action, {a: (n.visits, round(n.mean, 4))
                         for a, n in root.children.items()}


__all__ = ["LatentWorldModel", "TreeNode", "tree_sim"]
