"""Byte/hex-aware tokenizer for Looped Chimera 1B (pure Python).

Vocabulary layout (640 ids, matching ``ChimeraConfig.vocab_size``):

    0..255     raw byte values (lossless fallback for any byte string)
    256..511   hex-pair tokens: token 256+b represents the two ASCII hex
               characters of byte b (e.g. token for 0xAB renders "ab").
               These exist so hex dumps / reverse-engineering output can be
               emitted at one token per byte instead of two, while staying
               exactly decodable.
    512..639   special tokens (128 slots; defined names below, the rest
               reserved so the embedding table never has to change shape).

Encoding policy: text is UTF-8 encoded and emitted as byte tokens, with
recognised special-token spellings (``<think>`` etc.) emitted as their
special ids when ``allow_specials`` is set.  Hex-pair tokens are *not*
produced by the default text encoder (they would make plain text ambiguous
with hex dumps); they are produced by :meth:`encode_hex` and by the
Pseudo-AI runtime when it injects binary/hex material.  Decoding is the
exact inverse for byte tokens: any byte string round-trips losslessly,
including invalid UTF-8, NULs, and all 256 byte values.
"""

from __future__ import annotations

BYTE_OFFSET = 0
HEX_OFFSET = 256
SPECIAL_OFFSET = 512
VOCAB_SIZE = 640

SPECIAL_TOKENS: dict[str, int] = {}
def _special(name: str) -> int:
    tid = SPECIAL_OFFSET + len(SPECIAL_TOKENS)
    SPECIAL_TOKENS[name] = tid
    return tid

PAD = _special("<pad>")
BOS = _special("<bos>")
EOS = _special("<eos>")
# Fill-in-the-middle
FIM_PREFIX = _special("<fim_prefix>")
FIM_MIDDLE = _special("<fim_middle>")
FIM_SUFFIX = _special("<fim_suffix>")
FIM_PAD = _special("<fim_pad>")
# Deterministic-tool tags (Pseudo-AI mid-loop stage)
THINK = _special("<think>")
THINK_END = _special("</think>")
CALC = _special("<calc>")
CALC_END = _special("</calc>")
SOLVE = _special("<solve>")
SOLVE_END = _special("</solve>")
VERIFY = _special("<verify>")
VERIFY_END = _special("</verify>")
CITE = _special("<cite>")
CITE_END = _special("</cite>")
TOOL_RESULT = _special("<tool_result>")
TOOL_RESULT_END = _special("</tool_result>")
# Latent scratchpad: continuous hidden-state steps, no surface text.
LATENT_STEPS = [_special(f"<latent_step_{i}>") for i in range(4)]
# Encoder-free multimodal stream markers
IMAGE_START = _special("<image>")
IMAGE_END = _special("</image>")
AUDIO_START = _special("<audio>")
AUDIO_END = _special("</audio>")
# Chat roles
SYSTEM = _special("<system>")
USER = _special("<user>")
ASSISTANT = _special("<assistant>")
END_TURN = _special("<end_turn>")
MASK = _special("<mask>")          # block diffusion
SIM = _special("<sim>")            # simulator traces
SIM_END = _special("</sim>")
TREE_SIM = _special("<tree_sim>")  # MCTS search
TREE_SIM_END = _special("</tree_sim>")

ID_TO_SPECIAL = {v: k for k, v in SPECIAL_TOKENS.items()}
# Longest-first so e.g. </think> wins over any shorter prefix match.
_SPECIALS_BY_LENGTH = sorted(SPECIAL_TOKENS, key=len, reverse=True)

_HEX_DIGITS = "0123456789abcdef"


def hex_token(byte_value: int) -> int:
    if not 0 <= byte_value <= 255:
        raise ValueError(f"byte value out of range: {byte_value}")
    return HEX_OFFSET + byte_value


class ByteHexTokenizer:
    """Lossless byte tokenizer with hex-pair and special tokens."""

    vocab_size = VOCAB_SIZE

    def encode(self, text: str, *, allow_specials: bool = True,
               add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids: list[int] = [BOS] if add_bos else []
        if not allow_specials:
            ids.extend(text.encode("utf-8"))
        else:
            i = 0
            buf: list[str] = []
            def flush() -> None:
                if buf:
                    ids.extend("".join(buf).encode("utf-8"))
                    buf.clear()
            while i < len(text):
                matched = None
                if text[i] == "<":
                    for name in _SPECIALS_BY_LENGTH:
                        if text.startswith(name, i):
                            matched = name
                            break
                if matched is not None:
                    flush()
                    ids.append(SPECIAL_TOKENS[matched])
                    i += len(matched)
                else:
                    buf.append(text[i])
                    i += 1
            flush()
        if add_eos:
            ids.append(EOS)
        return ids

    def encode_bytes(self, data: bytes) -> list[int]:
        """Raw bytes -> byte tokens.  Exact inverse of decode_bytes."""
        return list(data)

    def encode_hex(self, data: bytes) -> list[int]:
        """Raw bytes -> hex-pair tokens (one token per byte, renders as
        two lowercase hex characters per token when decoded to text)."""
        return [HEX_OFFSET + b for b in data]

    def decode_bytes(self, ids: list[int]) -> bytes:
        """Byte tokens -> raw bytes.  Hex-pair tokens decode to the byte
        they name; special tokens are dropped (they carry no bytes)."""
        out = bytearray()
        for tid in ids:
            if BYTE_OFFSET <= tid < HEX_OFFSET:
                out.append(tid)
            elif HEX_OFFSET <= tid < SPECIAL_OFFSET:
                out.append(tid - HEX_OFFSET)
            elif tid in ID_TO_SPECIAL or SPECIAL_OFFSET <= tid < VOCAB_SIZE:
                continue
            else:
                raise ValueError(f"token id out of vocabulary: {tid}")
        return bytes(out)

    def decode(self, ids: list[int], *, errors: str = "replace") -> str:
        """Token ids -> text.  Byte runs are UTF-8 decoded; hex-pair tokens
        render as their two hex characters; specials render as their
        spelling.  For arbitrary binary data use :meth:`decode_bytes` --
        text decoding of invalid UTF-8 is lossy by nature."""
        parts: list[str] = []
        run = bytearray()
        def flush() -> None:
            if run:
                parts.append(bytes(run).decode("utf-8", errors=errors))
                run.clear()
        for tid in ids:
            if BYTE_OFFSET <= tid < HEX_OFFSET:
                run.append(tid)
            elif HEX_OFFSET <= tid < SPECIAL_OFFSET:
                flush()
                b = tid - HEX_OFFSET
                parts.append(_HEX_DIGITS[b >> 4] + _HEX_DIGITS[b & 0xF])
            elif tid in ID_TO_SPECIAL:
                flush()
                parts.append(ID_TO_SPECIAL[tid])
            elif SPECIAL_OFFSET <= tid < VOCAB_SIZE:
                flush()
                parts.append(f"<reserved_{tid - SPECIAL_OFFSET}>")
            else:
                raise ValueError(f"token id out of vocabulary: {tid}")
        flush()
        return "".join(parts)

    def is_special(self, tid: int) -> bool:
        return SPECIAL_OFFSET <= tid < VOCAB_SIZE
