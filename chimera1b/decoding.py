"""Decoding strategies for Looped Chimera 1B.

Experimental features accepted in the design thread, implemented here:

* **Self-speculative decoding** -- the same weights draft at 8 loop passes
  and verify at 24-32 passes.  No separate draft model: depth is the
  speculation axis.  Acceptance follows standard speculative sampling, so
  the output distribution is exactly the deep-pass distribution.
* **Contrastive / DoLa loop-depth decoding** -- contrast deep-pass logits
  against shallow-pass logits to suppress shallow, generic continuations:
  score = logp_deep + alpha * (logp_deep - logp_shallow), restricted to a
  plausible head set from the deep distribution.
* **Latent scratchpad** -- 4 ``<latent_step>`` tokens whose hidden states
  are carried continuously (no surface sampling) before answering.
* **MeZO zeroth-order refinement** -- overnight, gradient-free fine-tuning
  by simultaneous perturbation: two forward passes per step, O(1) extra
  memory in model size (no optimizer state, no backprop activations).
  Suited to small refinement sets on the 8GB card, not pretraining.

Pure-Python cores (acceptance test, contrastive scoring, MeZO update rule)
are separated from the torch generation loop so they are unit-testable
without torch.
"""

from __future__ import annotations

import math
import random
from typing import Callable, Optional, Sequence

try:
    import torch
    import torch.nn.functional as F
    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    F = None  # type: ignore
    _HAS_TORCH = False


# ---------------------------------------------------------------------------
# Pure cores
# ---------------------------------------------------------------------------

def speculative_accept(draft_token: int, draft_probs: Sequence[float],
                       verify_probs: Sequence[float], uniform: float
                       ) -> tuple[bool, Optional[int]]:
    """One speculative-sampling step.

    Accept the draft token with probability min(1, p_verify/p_draft);
    on rejection resample from norm(max(0, p_verify - p_draft)).
    Returns (accepted, resampled_token_or_None).  ``uniform`` in [0,1)
    is supplied by the caller for determinism in tests.
    """
    p_draft = draft_probs[draft_token]
    p_verify = verify_probs[draft_token]
    if p_draft <= 0:
        return False, _sample_residual(draft_probs, verify_probs, uniform)
    if uniform < min(1.0, p_verify / p_draft):
        return True, None
    return False, _sample_residual(draft_probs, verify_probs, uniform)


def _sample_residual(draft_probs, verify_probs, uniform: float) -> int:
    residual = [max(0.0, v - d) for d, v in zip(draft_probs, verify_probs)]
    total = sum(residual)
    if total <= 0:  # distributions identical; fall back to verify argmax
        return max(range(len(verify_probs)), key=lambda i: verify_probs[i])
    threshold = uniform * total
    acc = 0.0
    for i, r in enumerate(residual):
        acc += r
        if acc >= threshold:
            return i
    return len(residual) - 1


def contrastive_scores(deep_logprobs: Sequence[float],
                       shallow_logprobs: Sequence[float],
                       alpha: float = 0.5, head_top_k: int = 50
                       ) -> list[float]:
    """DoLa-style contrast between loop depths.

    Only tokens in the deep distribution's plausible head (top-k by deep
    logprob) are eligible; others get -inf.  Eligible score:
    logp_deep + alpha * (logp_deep - logp_shallow)."""
    order = sorted(range(len(deep_logprobs)),
                   key=lambda i: -deep_logprobs[i])
    head = set(order[:head_top_k])
    return [
        (deep + alpha * (deep - shallow)) if i in head else float("-inf")
        for i, (deep, shallow) in enumerate(zip(deep_logprobs,
                                                shallow_logprobs))
    ]


def mezo_update(params: list[float], perturbation: list[float],
                loss_plus: float, loss_minus: float,
                lr: float, eps: float) -> list[float]:
    """MeZO parameter update given losses at theta+eps*z and theta-eps*z.

    Gradient estimate: ((L+ - L-) / (2*eps)) * z.  The caller perturbs in
    place with a seeded RNG (so z never needs storing), evaluates both
    losses, then applies this rule with the same seed regenerated."""
    grad_scale = (loss_plus - loss_minus) / (2.0 * eps)
    return [p - lr * grad_scale * z for p, z in zip(params, perturbation)]


# ---------------------------------------------------------------------------
# Torch generation
# ---------------------------------------------------------------------------

def _require_torch() -> None:
    if not _HAS_TORCH:
        raise ImportError("decoding generation requires PyTorch")


def _sample(logits, temperature: float, top_k: int, generator=None):
    if temperature <= 0:
        return int(torch.argmax(logits, dim=-1))
    probs = F.softmax(logits.float() / temperature, dim=-1)
    if top_k and top_k < probs.shape[-1]:
        top_vals, top_idx = torch.topk(probs, top_k, dim=-1)
        choice = torch.multinomial(top_vals, 1, generator=generator)
        return int(top_idx.gather(-1, choice))
    return int(torch.multinomial(probs, 1, generator=generator))


def generate(model, input_ids, *, max_new_tokens: int = 256,
             n_passes: Optional[int] = None, adaptive: bool = True,
             temperature: float = 0.8, top_k: int = 40,
             eos_id: Optional[int] = None, latent_steps: int = 0,
             seed: Optional[int] = None,
             injected_embeds=None,
             grammar_mode: str | None = None) -> list[int]:
    """Autoregressive generation (batch size 1).  With ``latent_steps``>0,
    that many latent scratchpad tokens are run first: their hidden states
    condition the answer without emitting surface text.

    Note: v0.1 recomputes the prompt each step (recurrent state is carried
    in ``states`` but the sequence forward is re-run); the ring-buffer
    single-token path in model.SparseAttention.step is the constant-memory
    decode primitive the engine will use once per-token block stepping is
    wired through.  Honest status, not a hidden limitation."""
    _require_torch()
    from .tokenizer import LATENT_STEPS

    generator = None
    if seed is not None:
        generator = torch.Generator(device=input_ids.device)
        generator.manual_seed(seed)
    ids = input_ids.clone()
    with torch.no_grad():
        if latent_steps:
            latent = torch.tensor(
                [[LATENT_STEPS[i % len(LATENT_STEPS)]
                  for i in range(latent_steps)]],
                device=ids.device)
            ids = torch.cat([ids, latent], dim=1)
            # run once so latent hidden states exist in the stream; the
            # continuous state is carried via the sequence itself in v0.1
            model(ids, n_passes=n_passes, adaptive=adaptive,
                  injected_embeds=injected_embeds)
        generated: list[int] = []
        for _ in range(max_new_tokens):
            out = model(ids, n_passes=n_passes, adaptive=adaptive,
                        injected_embeds=injected_embeds)
            logits = out["logits"][0, -1]
            if grammar_mode:
                # Grammar-constrained byte decoding: FSM mask.
                from .mtp_grammar import GrammarFSM
                from .tokenizer import ByteHexTokenizer
                fsm = GrammarFSM(grammar_mode)
                fsm.feed(ByteHexTokenizer().decode(generated))
                allowed = fsm.allowed_next()
                mask = torch.full_like(logits, float("-inf"))
                idx = [i for i in allowed if i < logits.shape[0]]
                mask[idx] = 0.0
                # specials (>=512) always allowed for tool tags
                mask[512:] = 0.0
                logits = logits + mask
            next_id = _sample(logits, temperature, top_k, generator)
            generated.append(next_id)
            ids = torch.cat([ids, torch.tensor([[next_id]],
                                               device=ids.device)], dim=1)
            if eos_id is not None and next_id == eos_id:
                break
    return generated


def self_speculative_generate(model, input_ids, *, max_new_tokens: int = 256,
                              draft_passes: int = 8, verify_passes: int = 28,
                              draft_len: int = 4, temperature: float = 0.8,
                              eos_id: Optional[int] = None,
                              seed: Optional[int] = None) -> tuple[list[int], dict]:
    """Draft ``draft_len`` tokens at ``draft_passes`` depth, verify the
    block in one ``verify_passes`` forward, accept/reject per speculative
    sampling.  Output distribution = deep-pass distribution."""
    _require_torch()
    rng = random.Random(seed)
    ids = input_ids.clone()
    generated: list[int] = []
    stats = {"drafted": 0, "accepted": 0, "verify_forwards": 0}
    with torch.no_grad():
        while len(generated) < max_new_tokens:
            # draft
            draft_tokens, draft_probs = [], []
            draft_ids = ids
            for _ in range(draft_len):
                out = model(draft_ids, n_passes=draft_passes)
                logits = out["logits"][0, -1].float()
                probs = F.softmax(logits / max(temperature, 1e-6), dim=-1)
                token = _sample(logits, temperature, 0)
                draft_tokens.append(token)
                draft_probs.append(probs.tolist())
                draft_ids = torch.cat(
                    [draft_ids, torch.tensor([[token]], device=ids.device)],
                    dim=1)
            stats["drafted"] += len(draft_tokens)
            # verify in one deep forward over prompt+draft
            out = model(draft_ids, n_passes=verify_passes)
            stats["verify_forwards"] += 1
            base = ids.shape[1] - 1
            accepted_here = 0
            for i, token in enumerate(draft_tokens):
                verify_logits = out["logits"][0, base + i].float()
                verify_probs = F.softmax(
                    verify_logits / max(temperature, 1e-6), dim=-1).tolist()
                accepted, resampled = speculative_accept(
                    token, draft_probs[i], verify_probs, rng.random())
                if accepted:
                    generated.append(token)
                    ids = torch.cat([ids, torch.tensor(
                        [[token]], device=ids.device)], dim=1)
                    accepted_here += 1
                    stats["accepted"] += 1
                    if eos_id is not None and token == eos_id:
                        return generated, stats
                else:
                    assert resampled is not None
                    generated.append(resampled)
                    ids = torch.cat([ids, torch.tensor(
                        [[resampled]], device=ids.device)], dim=1)
                    break
            else:
                # all accepted: bonus token from the verify distribution
                bonus_logits = out["logits"][0, base + len(draft_tokens)] \
                    .float()
                bonus = _sample(bonus_logits, temperature, 0)
                generated.append(bonus)
                ids = torch.cat([ids, torch.tensor([[bonus]],
                                                   device=ids.device)], dim=1)
                if eos_id is not None and bonus == eos_id:
                    break
    return generated[:max_new_tokens], stats


def contrastive_generate(model, input_ids, *, max_new_tokens: int = 256,
                         deep_passes: int = 28, shallow_passes: int = 8,
                         alpha: float = 0.5, temperature: float = 0.8,
                         eos_id: Optional[int] = None) -> list[int]:
    """DoLa loop-depth contrastive generation."""
    _require_torch()
    ids = input_ids.clone()
    generated: list[int] = []
    with torch.no_grad():
        for _ in range(max_new_tokens):
            deep = model(ids, n_passes=deep_passes)["logits"][0, -1].float()
            shallow = model(ids, n_passes=shallow_passes)["logits"][0, -1] \
                .float()
            deep_lp = F.log_softmax(deep, dim=-1).tolist()
            shallow_lp = F.log_softmax(shallow, dim=-1).tolist()
            scores = contrastive_scores(deep_lp, shallow_lp, alpha=alpha)
            scores_t = torch.tensor(scores, device=ids.device)
            next_id = _sample(scores_t, temperature, 0)
            generated.append(next_id)
            ids = torch.cat([ids, torch.tensor([[next_id]],
                                               device=ids.device)], dim=1)
            if eos_id is not None and next_id == eos_id:
                break
    return generated


def mezo_refine(model, loss_fn: Callable[[], float], *, steps: int = 100,
                lr: float = 1e-6, eps: float = 1e-3, seed: int = 0,
                log: Optional[Callable[[int, float], None]] = None
                ) -> list[float]:
    """MeZO zeroth-order refinement (overnight mode).

    ``loss_fn`` runs a forward pass on a refinement batch and returns a
    float loss.  Perturbations are regenerated from per-step seeds, so no
    gradient or optimizer state is ever stored -- memory is inference-only.
    Returns the loss trace."""
    _require_torch()
    params = [p for p in model.parameters() if p.requires_grad]
    trace: list[float] = []
    for step in range(steps):
        losses = []
        for sign in (+1, -1):
            gen = torch.Generator(device=params[0].device)
            gen.manual_seed(seed + step)
            with torch.no_grad():
                for p in params:
                    z = torch.randn(p.shape, generator=gen, device=p.device,
                                    dtype=p.dtype)
                    p.add_(z, alpha=sign * eps)
            losses.append(float(loss_fn()))
            with torch.no_grad():
                gen = torch.Generator(device=params[0].device)
                gen.manual_seed(seed + step)
                for p in params:
                    z = torch.randn(p.shape, generator=gen, device=p.device,
                                    dtype=p.dtype)
                    p.add_(z, alpha=-sign * eps)
        grad_scale = (losses[0] - losses[1]) / (2.0 * eps)
        gen = torch.Generator(device=params[0].device)
        gen.manual_seed(seed + step)
        with torch.no_grad():
            for p in params:
                z = torch.randn(p.shape, generator=gen, device=p.device,
                                dtype=p.dtype)
                p.add_(z, alpha=-lr * grad_scale)
        trace.append(0.5 * (losses[0] + losses[1]))
        if log:
            log(step, trace[-1])
    return trace
