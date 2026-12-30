"""Activation checkpointing modes: none | gpu | cpu_offload.

``gpu`` is plain ``torch.utils.checkpoint`` (recompute in backward,
boundary activations resident on GPU).  ``cpu_offload`` is a custom
checkpoint that additionally moves the segment-boundary tensors to CPU
RAM (pinned memory when CUDA is available) during forward and reloads
them for the backward recompute, so resident activation VRAM is roughly
one segment's boundary + one segment's recompute peak instead of every
segment's boundary.  Applied per macro-block loop pass (72 segments at
12 passes x 6 blocks).

Correctness details that matter for this model:

* Recurrent state is part of the checkpoint boundary.  Block inputs and
  outputs are arbitrary nested structures (state dicts with tensors,
  tuples, ``None``s, ROSA python history lists, aux dicts), so both are
  flattened to tensor leaves + a structure spec.  Non-tensor leaves are
  deep-copied at save time: ROSA mutates its history list in place
  during forward, and the backward recompute must replay from the
  pre-forward snapshot, not append a second time to the live list.
* RNG state (CPU + CUDA) is saved at forward and restored before the
  backward recompute, matching ``torch.utils.checkpoint`` semantics for
  dropout-like ops (the model currently has none, but the contract is
  kept so adding one cannot silently break equivalence).
* Only designated output leaves are differentiable.  Aux diagnostics
  (expert loads, surprise scores, router scores) are detached by design
  in the model; routing them through the autograd Function would attach
  a grad_fn to tensors callers treat as constants.  The model passes a
  selector; the generic default treats every tensor output as
  differentiable.
* Parameters are not checkpoint inputs (they are closed over by the
  block module); the backward recompute's ``autograd.backward`` populates
  their ``.grad`` directly, exactly as ``torch.utils.checkpoint`` does.
  Interaction with LOMO: LOMO hooks fire during that recompute-backward,
  so a parameter can be updated in place while later segments have yet
  to recompute.  Segment recomputes read current parameter values for
  the ops whose backward needs weights, so LOMO + checkpointing is an
  approximation of the fused-backward ideal (as is LOMO itself); the
  trainer documents this and the combination is allowed, not silent.

Tradeoff honesty: CPU offload trades PCIe transfers for VRAM.  Each
segment boundary (``B*T*d`` bf16; ~1.6MB at micro-batch 1, TBPTT chunk
512, d=1536) crosses PCIe twice per step (down in forward, up in
backward), times 72 segments ~= 230MB/step at 12 passes -- at PCIe 3.0
x16 (~12GB/s effective) that is ~20ms/step if fully serialized, less
with pinned memory + non-blocking copies overlapped by compute.  Whether
that beats plain GPU checkpointing depends on how VRAM-bound the run is;
on an 8GB card the point is residency headroom (larger chunk/passes),
not raw speed.  Throughput on Stanley's RTX 3070 is unmeasured until run
there; no speedup is claimed.
"""

from __future__ import annotations

import copy
from typing import Callable, Optional

try:
    import torch
    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    _HAS_TORCH = False


def _is_tensor(obj) -> bool:
    return _HAS_TORCH and isinstance(obj, torch.Tensor)


def _flatten(obj, tensors: list, path: tuple = ()):
    """Flatten nested dict/list/tuple structure to (spec, tensor leaves).
    Spec nodes: ('tensor', index, path) | ('dict', [(k, spec)...]) |
    ('list'|'tuple', [spec...]) | ('leaf', deepcopy_of_value)."""
    if _is_tensor(obj):
        index = len(tensors)
        tensors.append(obj)
        return ("tensor", index, path)
    if isinstance(obj, dict):
        return ("dict", [(k, _flatten(v, tensors, path + (k,)))
                         for k, v in obj.items()])
    if isinstance(obj, (list, tuple)):
        kind = "list" if isinstance(obj, list) else "tuple"
        return (kind, [_flatten(v, tensors, path + (i,))
                       for i, v in enumerate(obj)])
    return ("leaf", copy.deepcopy(obj))


def _unflatten(spec, tensors: list):
    kind = spec[0]
    if kind == "tensor":
        return tensors[spec[1]]
    if kind == "dict":
        return {k: _unflatten(s, tensors) for k, s in spec[1]}
    if kind == "list":
        return [_unflatten(s, tensors) for s in spec[1]]
    if kind == "tuple":
        return tuple(_unflatten(s, tensors) for s in spec[1])
    return copy.deepcopy(spec[1])


def _tensor_paths(spec, out: list) -> None:
    if spec[0] == "tensor":
        out.append((spec[1], spec[2]))
    elif spec[0] == "dict":
        for _k, s in spec[1]:
            _tensor_paths(s, out)
    elif spec[0] in ("list", "tuple"):
        for s in spec[1]:
            _tensor_paths(s, out)


if _HAS_TORCH:

    class _CpuOffloadCheckpoint(torch.autograd.Function):
        """Recompute checkpoint with CPU-offloaded boundary tensors.

        ``forward(ctx, fn, input_spec, output_selector, *input_tensors)``
        returns only the differentiable output tensor leaves; the wrapper
        reconstructs the full output structure.
        """

        @staticmethod
        def forward(ctx, fn, input_spec, output_selector, *input_tensors):
            ctx.fn = fn
            ctx.input_spec = input_spec
            ctx.output_selector = output_selector
            ctx.input_requires_grad = [t.requires_grad
                                       for t in input_tensors]
            ctx.input_devices = [t.device for t in input_tensors]
            # Offload boundary tensors to CPU (pinned when CUDA, so the
            # reload copy can be non-blocking).  CPU tensors are cloned
            # so in-place mutation downstream cannot corrupt the snapshot.
            offloaded = []
            for t in input_tensors:
                if t.is_cuda:
                    cpu = torch.empty(t.shape, dtype=t.dtype,
                                      device="cpu", pin_memory=True)
                    cpu.copy_(t.detach(), non_blocking=True)
                    offloaded.append(cpu)
                else:
                    offloaded.append(t.detach().clone())
            ctx.offloaded_inputs = offloaded
            ctx.cpu_rng_state = torch.get_rng_state()
            ctx.cuda_rng_state = torch.cuda.get_rng_state_all() \
                if torch.cuda.is_available() else None
            with torch.no_grad():
                detached = [t.detach() for t in input_tensors]
                args = _unflatten(input_spec, detached)
                outputs = fn(*args)
            out_tensors: list = []
            ctx.output_spec = _flatten(outputs, out_tensors)
            paths = []
            _tensor_paths(ctx.output_spec, paths)
            ctx.diff_indices = []
            ctx.const_outputs = {}
            diff_outputs = []
            for index, path in paths:
                if output_selector is None or output_selector(path):
                    ctx.diff_indices.append(index)
                    diff_outputs.append(out_tensors[index])
                else:
                    ctx.const_outputs[index] = out_tensors[index].detach()
            return tuple(diff_outputs)

        @staticmethod
        def backward(ctx, *grad_outputs):
            # Restore RNG so recompute replays forward randomness, then
            # put back the pre-backward RNG state so checkpointing does
            # not perturb the caller's random stream.
            caller_cpu_rng = torch.get_rng_state()
            caller_cuda_rng = torch.cuda.get_rng_state_all() \
                if torch.cuda.is_available() else None
            torch.set_rng_state(ctx.cpu_rng_state)
            if ctx.cuda_rng_state is not None and \
                    torch.cuda.is_available():
                torch.cuda.set_rng_state_all(ctx.cuda_rng_state)
            reloaded = []
            for cpu_tensor, device, requires in zip(
                    ctx.offloaded_inputs, ctx.input_devices,
                    ctx.input_requires_grad):
                if device.type == "cuda":
                    t = cpu_tensor.to(device, non_blocking=True)
                else:
                    t = cpu_tensor.clone()
                t = t.detach()
                t.requires_grad_(requires)
                reloaded.append(t)
            ctx.offloaded_inputs = []  # free CPU copies promptly
            with torch.enable_grad():
                args = _unflatten(ctx.input_spec, reloaded)
                outputs = ctx.fn(*args)
            torch.set_rng_state(caller_cpu_rng)
            if caller_cuda_rng is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(caller_cuda_rng)
            out_tensors: list = []
            _flatten(outputs, out_tensors)
            diff_outputs = [out_tensors[i] for i in ctx.diff_indices]
            # Only outputs connected to the graph can receive grads;
            # passthrough state tensors may be leaves (detached state).
            # Skip exactly-zero grad outputs: their contribution is zero
            # anyway, and skipping preserves .grad=None for parameters
            # only feeding unused outputs (e.g. halting gate in
            # fixed-pass mode), matching no-checkpoint semantics.
            connected = [(o, g) for o, g in zip(diff_outputs, grad_outputs)
                         if o.requires_grad and g is not None
                         and bool(g.abs().max() > 0)]
            if connected:
                torch.autograd.backward(
                    [o for o, _g in connected], [g for _o, g in connected])
            input_grads = tuple(
                t.grad if requires else None
                for t, requires in zip(reloaded, ctx.input_requires_grad))
            return (None, None, None) + input_grads

    def cpu_offload_checkpoint(fn: Callable, *args,
                               output_selector: Optional[Callable] = None):
        """Run ``fn(*args)`` under CPU-offloaded activation checkpointing.

        ``args``/return value may be nested dict/list/tuple structures
        containing tensors and plain leaves.  ``output_selector(path)``
        decides which tensor output leaves are differentiable (path is a
        tuple of dict keys / indices from the output root); default: all.
        Outside training / without grad, this is a plain call.
        """
        if not torch.is_grad_enabled():
            return fn(*args)
        input_tensors: list = []
        input_spec = _flatten(args, input_tensors)
        if not any(t.requires_grad for t in input_tensors) and \
                not any(p.requires_grad for p in
                        getattr(fn, "parameters", lambda: [])()):
            return fn(*args)
        # The Function returns differentiable leaves only; const leaves
        # and the output spec ride on a holder the Function fills via
        # closure over ctx attributes -- retrieve them by re-running the
        # flatten bookkeeping here through a wrapper object.
        holder: dict = {}

        def recording_fn(*inner_args):
            outputs = fn(*inner_args)
            if "spec" not in holder:
                tensors: list = []
                holder["spec"] = _flatten(outputs, tensors)
                paths = []
                _tensor_paths(holder["spec"], paths)
                holder["diff_indices"] = [
                    i for i, path in paths
                    if output_selector is None or output_selector(path)]
                holder["const"] = {
                    i: tensors[i].detach() for i, path in paths
                    if i not in holder["diff_indices"]}
            return outputs

        diff_outputs = _CpuOffloadCheckpoint.apply(
            recording_fn, input_spec, output_selector, *input_tensors)
        if not isinstance(diff_outputs, tuple):
            diff_outputs = (diff_outputs,)
        all_tensors: list = []
        spec = holder["spec"]
        paths = []
        _tensor_paths(spec, paths)
        by_index = dict(zip(holder["diff_indices"], diff_outputs))
        by_index.update(holder["const"])
        ordered = [by_index[i] for i, _path in sorted(paths)]
        return _unflatten(spec, ordered)

    def checkpoint_segment(fn: Callable, *args, mode: str = "gpu",
                           output_selector: Optional[Callable] = None):
        """Dispatch on activation-checkpoint mode.  ``fn`` is a module or
        callable taking ``args`` (nested structures allowed in all modes;
        ``gpu`` uses non-reentrant torch checkpoint which handles them).
        """
        if mode == "none" or not torch.is_grad_enabled():
            return fn(*args)
        if mode == "gpu":
            return torch.utils.checkpoint.checkpoint(
                fn, *args, use_reentrant=False)
        if mode == "cpu_offload":
            return cpu_offload_checkpoint(
                fn, *args, output_selector=output_selector)
        raise ValueError(f"unknown activation_checkpoint mode: {mode!r}")

else:  # pragma: no cover
    cpu_offload_checkpoint = checkpoint_segment = None  # type: ignore
