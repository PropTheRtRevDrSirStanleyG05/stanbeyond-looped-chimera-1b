"""Fused chunked cross-entropy + optional Liger-Kernel integration.

``chunked_cross_entropy`` computes LM loss from hidden states and the
(tied) embedding weight without materializing the full ``[B*T, vocab]``
logits tensor or its gradient: a custom autograd Function processes
sequence chunks, forward under ``no_grad`` accumulating the loss sum,
backward recomputing each chunk's logits and accumulating
``grad_hidden`` / ``grad_weight`` chunk by chunk.  Peak logits memory is
``chunk_size * vocab`` instead of ``B*T * vocab``.  Exact equivalence to
``F.cross_entropy`` (including ``ignore_index``) is asserted in tests,
forward and gradient.

Honesty about scale: this model's vocabulary is 640, so full logits at
TBPTT chunk 512 are 512x640 -- already small.  Chunked CE is not where
the 8GB win comes from today; it future-proofs a larger vocabulary and
caps peak memory when sequence length x loop passes grow, at the cost of
recomputing chunk logits in backward (one extra ``hidden @ W^T`` per
chunk).  It is wired as the default loss path because the cost is small
and the equivalence is exact.

Optional logit softcapping (Gemma-style ``c * tanh(logits / c)``) and
z-loss (``z_weight * mean(logsumexp(logits)^2)`` over valid positions)
are supported with correct derivatives; both default off.

Liger-Kernel (linkedin/Liger-Kernel, Triton fused ops) is an *optional*
integration behind ``use_liger=False``: when enabled, importable, and on
CUDA, its fused linear cross-entropy is used; any failure falls back to
the chunked PyTorch implementation with a printed warning, once.  Liger
is Triton-based: RTX 3070 (Ampere, sm_86) is supported on Linux; on
Windows Triton comes from the community ``triton-windows`` build and is
not guaranteed, so the Windows GUI must -- and does -- work without it.
Liger is never a hard dependency (commented optional in
requirements.txt).  Only fused linear CE maps genuinely onto this
architecture; Liger's RMSNorm/SwiGLU kernels are not wired because the
model's norm is a custom module and SwiGLU runs inside routed experts
with token masking -- claiming those integrations would be decoration.
"""

from __future__ import annotations

from typing import Optional

try:
    import torch
    import torch.nn.functional as F
    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    F = None  # type: ignore
    _HAS_TORCH = False

_liger_warned = False


def liger_available() -> bool:
    """True when liger_kernel imports and CUDA is present."""
    if not _HAS_TORCH or not torch.cuda.is_available():
        return False
    try:
        import liger_kernel  # noqa: F401
        return True
    except ImportError:
        return False


if _HAS_TORCH:

    class _ChunkedCrossEntropy(torch.autograd.Function):
        """Exact chunked CE.  Inputs: hidden (N, d), weight (V, d),
        labels (N,) long.  Loss = mean over valid (label != ignore)
        positions of CE, plus optional z-loss; optional softcap."""

        @staticmethod
        def _chunk_logits(hidden_chunk, weight, softcap):
            logits = hidden_chunk.float() @ weight.float().T
            if softcap:
                logits = softcap * torch.tanh(logits / softcap)
            return logits

        @staticmethod
        def forward(ctx, hidden, weight, labels, chunk_size, ignore_index,
                    z_loss_weight, softcap):
            ctx.save_for_backward(hidden, weight, labels)
            ctx.chunk_size = chunk_size
            ctx.ignore_index = ignore_index
            ctx.z_loss_weight = z_loss_weight
            ctx.softcap = softcap
            valid = labels != ignore_index
            ctx.valid_count = int(valid.sum())
            if ctx.valid_count == 0:
                return hidden.new_zeros((), dtype=torch.float32)
            total = hidden.new_zeros((), dtype=torch.float32)
            with torch.no_grad():
                for start in range(0, hidden.shape[0], chunk_size):
                    end = min(start + chunk_size, hidden.shape[0])
                    chunk_labels = labels[start:end]
                    if not bool((chunk_labels != ignore_index).any()):
                        continue
                    logits = _ChunkedCrossEntropy._chunk_logits(
                        hidden[start:end], weight, softcap)
                    total = total + F.cross_entropy(
                        logits, chunk_labels, ignore_index=ignore_index,
                        reduction="sum")
                    if z_loss_weight:
                        lse = torch.logsumexp(logits, dim=-1)
                        mask = chunk_labels != ignore_index
                        total = total + z_loss_weight * \
                            (lse[mask] ** 2).sum()
            return total / ctx.valid_count

        @staticmethod
        def backward(ctx, grad_output):
            hidden, weight, labels = ctx.saved_tensors
            if ctx.valid_count == 0:
                return (torch.zeros_like(hidden), torch.zeros_like(weight),
                        None, None, None, None, None)
            grad_hidden = torch.zeros_like(hidden, dtype=torch.float32)
            grad_weight = torch.zeros_like(weight, dtype=torch.float32)
            scale = grad_output.float() / ctx.valid_count
            for start in range(0, hidden.shape[0], ctx.chunk_size):
                end = min(start + ctx.chunk_size, hidden.shape[0])
                chunk_labels = labels[start:end]
                mask = chunk_labels != ctx.ignore_index
                if not bool(mask.any()):
                    continue
                hidden_chunk = hidden[start:end].float()
                raw_logits = hidden_chunk @ weight.float().T
                if ctx.softcap:
                    logits = ctx.softcap * torch.tanh(
                        raw_logits / ctx.softcap)
                else:
                    logits = raw_logits
                probs = torch.softmax(logits, dim=-1)
                dlogits = probs.clone()  # probs reused for z-loss
                rows = torch.arange(end - start, device=labels.device)
                dlogits[rows[mask], chunk_labels[mask]] -= 1.0
                dlogits = dlogits * mask.unsqueeze(1)
                if ctx.z_loss_weight:
                    lse = torch.logsumexp(logits, dim=-1)
                    # d/dlogits z_weight * lse^2 = 2*z_weight*lse*probs
                    dlogits = dlogits + ctx.z_loss_weight * \
                        (2.0 * lse).unsqueeze(1) * probs * \
                        mask.unsqueeze(1)
                if ctx.softcap:
                    # d capped / d raw = 1 - (capped/c)^2
                    dlogits = dlogits * (1.0 - (logits / ctx.softcap) ** 2)
                dlogits = dlogits * scale
                grad_hidden[start:end] = dlogits @ weight.float()
                grad_weight += dlogits.T @ hidden_chunk
            return (grad_hidden.to(hidden.dtype),
                    grad_weight.to(weight.dtype),
                    None, None, None, None, None)

    def _liger_fused_linear_ce(hidden_flat, weight, labels, ignore_index):
        """Try Liger's fused linear cross-entropy; raise on any mismatch
        so the caller falls back cleanly."""
        from liger_kernel.transformers.fused_linear_cross_entropy import (
            LigerFusedLinearCrossEntropyLoss)
        loss_fn = LigerFusedLinearCrossEntropyLoss(
            ignore_index=ignore_index)
        return loss_fn(hidden_flat, weight, labels)

    def chunked_cross_entropy(hidden, weight, labels, chunk_size: int = 1024,
                              ignore_index: int = -100,
                              z_loss_weight: float = 0.0,
                              softcap: Optional[float] = None,
                              use_liger: bool = False):
        """LM cross-entropy from hidden states without full logits.

        ``hidden``: (..., d); ``weight``: (vocab, d) tied head;
        ``labels``: (...) long, already shifted by the caller.
        Returns scalar mean loss over valid positions (0 if none valid,
        matching a guarded ``F.cross_entropy`` -- which itself returns
        NaN for all-ignored; returning 0 with zero grads is the safer
        training behavior and is documented here).
        """
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        hidden_flat = hidden.reshape(-1, hidden.shape[-1])
        labels_flat = labels.reshape(-1)
        if use_liger:
            global _liger_warned
            if liger_available() and hidden_flat.is_cuda and \
                    not z_loss_weight and not softcap:
                try:
                    return _liger_fused_linear_ce(
                        hidden_flat, weight, labels_flat, ignore_index)
                except Exception as exc:  # API drift / Triton failure
                    if not _liger_warned:
                        print(f"[losses] Liger fused CE unavailable "
                              f"({type(exc).__name__}: {exc}); falling "
                              f"back to chunked PyTorch CE.")
                        _liger_warned = True
            elif not _liger_warned:
                print("[losses] use_liger=True but liger_kernel/CUDA not "
                      "available (or z-loss/softcap requested); using "
                      "chunked PyTorch CE. This is expected on Windows "
                      "without triton-windows.")
                _liger_warned = True
        return _ChunkedCrossEntropy.apply(
            hidden_flat, weight, labels_flat, chunk_size, ignore_index,
            float(z_loss_weight), float(softcap) if softcap else 0.0)

else:  # pragma: no cover
    chunked_cross_entropy = None  # type: ignore
