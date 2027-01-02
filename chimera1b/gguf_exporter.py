"""GGUF export by weight unrolling.

The looped model shares six unique macro-blocks across 8-32 passes.  For
storage/interchange we *unroll* the shared weights into a fixed-depth layer
list: 8 passes -> 48 layers ("fast"), 24 passes -> 144 layers ("deep").
The unrolled file duplicates the shared tensors per pass, so it is much
larger than the looped checkpoint -- that duplication is exactly what
looping avoids at runtime, and it is documented rather than hidden.

Honest compatibility note: stock LM Studio / llama.cpp CANNOT run this
file.  The architecture string is the custom ``looped-chimera`` and the
tensors encode Chimera recurrent branches (TTT fast weights, delta-rule
state, ROSA tables, TITANS memory, JEPA predictor) that no stock runtime
implements, and stock runtimes cannot pause generation for Pseudo-AI
deterministic tools.  GGUF here is a storage + unroll format (and a path
to llama.cpp *quantization tooling*); the full runtime is this repo's
engine (see api_server.py).  Do not claim LM Studio compatibility.

Tensor-name mapping (source -> unrolled), for pass p, block b,
layer L = p * n_blocks + b:
    blocks.{b}.norm1.weight            -> blk.{L}.attn_norm.weight
    blocks.{b}.norm2.weight            -> blk.{L}.ffn_norm.weight
    blocks.{b}.mixer.branches.*        -> blk.{L}.chimera.*
    blocks.{b}.mixer.branch_gate.*     -> blk.{L}.chimera.branch_gate.*
    blocks.{b}.moe.shared_expert.*     -> blk.{L}.ffn_shared.*
    blocks.{b}.moe.experts.{e}.*       -> blk.{L}.ffn_exp.{e}.*
    blocks.{b}.moe.router.weight       -> blk.{L}.ffn_gate_inp.weight
    blocks.{b}.moe.router_bias         -> blk.{L}.ffn_gate_bias
    blocks.{b}.adaln_* / halting / inject_gate
                                       -> blk.{L}.loop_adaln_* / loop_halt /
                                          loop_inject_gate
    embedding.weight                   -> token_embd.weight (tied head)
    loop_embedding.weight              -> loop_embd.weight
    final_norm.weight                  -> output_norm.weight
    attention.*                        -> sparse_attn.*
    vision_* / audio_*                 -> vision.* / audio.*
JEPA EMA target buffers are exported too (blk.{L}.chimera.jepa.ema_target)
so the file is a complete record; inference runtimes may drop them.
"""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
from typing import Mapping, Optional, Sequence

from .config import ChimeraConfig

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
# GGUF metadata value types
_T_UINT32, _T_INT32, _T_FLOAT32, _T_BOOL, _T_STRING, _T_ARRAY = 4, 5, 6, 7, 8, 9
# GGML tensor types
_GGML_F32, _GGML_F16 = 0, 1


class ExportError(RuntimeError):
    pass


def unroll_mapping(source_names: Sequence[str], cfg: ChimeraConfig,
                   passes: int) -> dict[str, str]:
    """Map unrolled tensor name -> source tensor name for ``passes`` depth.
    Pure function; unit-tested without any checkpoint."""
    if passes <= 0:
        raise ValueError("passes must be positive")
    mapping: dict[str, str] = {}
    for name in source_names:
        if name.startswith("blocks."):
            parts = name.split(".", 2)
            block = int(parts[1])
            rest = parts[2]
            for p in range(passes):
                layer = p * cfg.n_blocks + block
                mapping[_block_tensor_name(layer, rest)] = name
        else:
            mapping[_global_tensor_name(name)] = name
    return mapping


def _block_tensor_name(layer: int, rest: str) -> str:
    prefix = f"blk.{layer}."
    replacements = [
        ("norm1.", "attn_norm."),
        ("norm2.", "ffn_norm."),
        ("mixer.branches.", "chimera."),
        ("mixer.branch_gate.", "chimera.branch_gate."),
        ("moe.shared_expert.", "ffn_shared."),
        ("moe.experts.", "ffn_exp."),
        ("moe.router.weight", "ffn_gate_inp.weight"),
        ("moe.router_bias", "ffn_gate_bias"),
        ("adaln_down.", "loop_adaln_down."),
        ("adaln_up.", "loop_adaln_up."),
        ("halting.", "loop_halt."),
        ("inject_gate", "loop_inject_gate"),
    ]
    for old, new in replacements:
        if rest.startswith(old):
            return prefix + new + rest[len(old):]
    return prefix + rest


def _global_tensor_name(name: str) -> str:
    replacements = [
        ("embedding.weight", "token_embd.weight"),
        ("loop_embedding.weight", "loop_embd.weight"),
        ("final_norm.weight", "output_norm.weight"),
        ("attention.", "sparse_attn."),
        ("vision_proj.", "vision.proj."),
        ("vision_x.", "vision.coord_x."),
        ("vision_y.", "vision.coord_y."),
        ("vision_norm.", "vision.norm."),
        ("audio_proj.", "audio.proj."),
        ("audio_norm.", "audio.norm."),
    ]
    for old, new in replacements:
        if name.startswith(old):
            return new + name[len(old):]
    return name


def _pack_string(s: str) -> bytes:
    encoded = s.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _pack_metadata(key: str, value) -> bytes:
    out = _pack_string(key)
    if isinstance(value, bool):
        out += struct.pack("<I", _T_BOOL) + struct.pack("<B", int(value))
    elif isinstance(value, int):
        out += struct.pack("<I", _T_INT32) + struct.pack("<i", value)
    elif isinstance(value, float):
        out += struct.pack("<I", _T_FLOAT32) + struct.pack("<f", value)
    elif isinstance(value, str):
        out += struct.pack("<I", _T_STRING) + _pack_string(value)
    elif isinstance(value, (list, tuple)):
        out += struct.pack("<I", _T_ARRAY)
        if value and isinstance(value[0], str):
            out += struct.pack("<I", _T_STRING)
            out += struct.pack("<Q", len(value))
            for item in value:
                out += _pack_string(str(item))
        else:
            out += struct.pack("<I", _T_INT32)
            out += struct.pack("<Q", len(value))
            for item in value:
                out += struct.pack("<i", int(item))
    else:
        raise ExportError(f"unsupported metadata type for {key}: {type(value)}")
    return out


def write_gguf(path: str, tensors: Mapping[str, tuple[Sequence[int], bytes]],
               metadata: Mapping[str, object], *, alignment: int = 32,
               tensor_type: int = _GGML_F32) -> int:
    """Write a GGUF v3 file.  ``tensors`` maps name -> (shape, raw bytes)
    with shape in PyTorch order (reversed to GGML order on disk, per the
    format spec).  Returns bytes written."""
    items = sorted(tensors.items())
    header = GGUF_MAGIC + struct.pack(
        "<IQQ", GGUF_VERSION, len(items), len(metadata))
    meta = b"".join(_pack_metadata(k, v) for k, v in sorted(metadata.items()))
    # tensor infos with offsets relative to the data section
    infos = b""
    offset = 0
    blobs: list[bytes] = []
    for name, (shape, raw) in items:
        ggml_shape = list(reversed(shape)) or [1]
        infos += _pack_string(name)
        infos += struct.pack("<I", len(ggml_shape))
        for dim in ggml_shape:
            infos += struct.pack("<Q", int(dim))
        infos += struct.pack("<I", tensor_type)
        infos += struct.pack("<Q", offset)
        blobs.append(raw)
        offset += len(raw)
        pad = (-offset) % alignment
        if pad:
            blobs.append(b"\x00" * pad)
            offset += pad
    prefix = header + meta + infos
    data_pad = (-len(prefix)) % alignment
    with open(path, "wb") as fh:
        fh.write(prefix)
        fh.write(b"\x00" * data_pad)
        for blob in blobs:
            fh.write(blob)
    return len(prefix) + data_pad + offset


def _tensor_bytes(array, dtype: str) -> tuple[list[int], bytes]:
    """Convert a numpy/torch/list tensor to (shape, raw little-endian)."""
    if hasattr(array, "detach"):  # torch tensor
        array = array.detach().cpu().float().numpy()
    try:
        import numpy as np
        arr = np.asarray(array, dtype=np.float32)
        if dtype == "f16":
            arr = arr.astype(np.float16)
        return list(arr.shape), arr.tobytes(order="C")
    except ImportError:  # pragma: no cover - numpy is a stated dependency
        flat = list(array)  # type: ignore[arg-type]
        return [len(flat)], struct.pack(f"<{len(flat)}f", *flat)


def export_unrolled(state_dict: Mapping[str, object], cfg: ChimeraConfig,
                    out_path: str, *, passes: int = 8,
                    dtype: str = "f32") -> dict:
    """Export a looped checkpoint state dict as an unrolled GGUF.

    ``passes=8`` is the fast variant, ``passes=24`` the deep variant."""
    if dtype not in ("f32", "f16"):
        raise ExportError(f"unsupported export dtype {dtype!r} (f32/f16; "
                          "use quantize_gguf for IQ3_M/Q4_K_M)")
    mapping = unroll_mapping(list(state_dict.keys()), cfg, passes)
    tensors: dict[str, tuple[Sequence[int], bytes]] = {}
    for unrolled_name, source_name in mapping.items():
        tensors[unrolled_name] = _tensor_bytes(state_dict[source_name], dtype)
    from .tokenizer import SPECIAL_TOKENS
    vocab = [f"<byte_{i}>" for i in range(256)] \
        + [f"<hex_{i:02x}>" for i in range(256)] \
        + [name for name, _ in sorted(SPECIAL_TOKENS.items(),
                                      key=lambda kv: kv[1])] \
        + [f"<reserved_{i}>" for i in range(
            cfg.vocab_size - 512 - len(SPECIAL_TOKENS))]
    metadata: dict[str, object] = {
        "general.architecture": "looped-chimera",
        "general.name": f"STANBEYOND Looped Chimera 1B ({passes}-pass unroll)",
        "general.file_type": 0 if dtype == "f32" else 1,
        "looped-chimera.block_count": passes * cfg.n_blocks,
        "looped-chimera.unique_block_count": cfg.n_blocks,
        "looped-chimera.unrolled_passes": passes,
        "looped-chimera.embedding_length": cfg.d_model,
        "looped-chimera.vocab_size": cfg.vocab_size,
        "looped-chimera.moe_expert_count": cfg.n_routed_experts,
        "looped-chimera.moe_expert_used_count": cfg.moe_top_k,
        "looped-chimera.generation_mode": getattr(
            cfg, "generation_mode", "autoregressive"),
        "looped-chimera.dual_mode_shared_weights": True,
        "looped-chimera.live_consolidation": bool(
            getattr(cfg, "live_consolidation", False)),
        "looped-chimera.moe_intermediate_size": cfg.moe_inter,
        "looped-chimera.attention.head_count": cfg.attn_q_heads,
        "looped-chimera.attention.head_count_kv": cfg.attn_kv_heads,
        "looped-chimera.attention.ring_slots": cfg.ring_slots,
        "looped-chimera.attention.nope": True,
        "tokenizer.ggml.model": "byte-hex",
        "tokenizer.ggml.tokens": vocab,
    }
    written = write_gguf(out_path, tensors, metadata,
                         tensor_type=_GGML_F32 if dtype == "f32"
                         else _GGML_F16)
    return {"path": out_path, "passes": passes,
            "layers": passes * cfg.n_blocks, "tensors": len(tensors),
            "bytes": written,
            "note": "Custom looped-chimera architecture: stock LM Studio / "
                    "llama.cpp cannot run this file. GGUF is storage + "
                    "unroll format; use this repo's engine."}


def load_state_dict(path: str) -> dict:
    """Load a checkpoint (.pt via torch, .npz via numpy)."""
    if path.endswith(".npz"):
        import numpy as np
        with np.load(path) as data:
            return {k: data[k] for k in data.files}
    try:
        import torch
    except ImportError:
        raise ExportError(
            f"{path}: loading .pt checkpoints requires PyTorch; export an "
            ".npz state dict or install torch.") from None
    checkpoint = torch.load(path, map_location="cpu")
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    return checkpoint


def quantize_gguf(in_path: str, out_path: str, quant: str = "Q4_K_M",
                  llama_quantize: Optional[str] = None) -> str:
    """Quantize with llama.cpp's llama-quantize when present.

    Supported targets: IQ3_M, Q4_K_M (and anything else the installed tool
    accepts).  IQ3_M quality depends on an importance matrix; pass one via
    the tool's own flags outside this wrapper if you have it.  Raises a
    clear error when the tool is absent -- never silently skips."""
    if quant not in ("IQ3_M", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"):
        raise ExportError(f"unsupported quantization {quant!r}")
    binary = llama_quantize or os.environ.get("LLAMA_QUANTIZE") \
        or shutil.which("llama-quantize") or shutil.which("quantize")
    if not binary:
        raise ExportError(
            "llama-quantize not found. Install llama.cpp and put "
            "llama-quantize on PATH (or set LLAMA_QUANTIZE=/path/to/it), "
            f"then re-run to produce {quant}. The unquantized GGUF at "
            f"{in_path} is already written and valid as storage format.")
    result = subprocess.run([binary, in_path, out_path, quant],
                            capture_output=True, text=True)
    if result.returncode != 0:
        raise ExportError(
            f"llama-quantize failed ({result.returncode}): "
            f"{result.stderr.strip()[-500:]}")
    return out_path
