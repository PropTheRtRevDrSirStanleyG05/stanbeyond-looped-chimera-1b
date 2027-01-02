"""Code-safe translator layer.

The model is trained purely on English + programming languages; no
parameters are spent on conversational languages.  Multilingual function
is retained by translating prose around the model:

    user text (any language) --translate_in--> English --> model
    model output (English + code) --translate_out--> user language

The hard requirement is that translation must NEVER touch code.  Before
any backend sees the text, protected spans are shielded behind
placeholders and restored afterwards with verification:

  * fenced code blocks (``` ... ```, including unclosed fences)
  * inline code (`...`)
  * JSON objects/arrays (balanced, parse-verified)
  * tool tags and their contents (<calc>..</calc>, <verify>, <cite>,
    <fim_prefix>/<fim_middle>/<fim_suffix>/<fim_pad>, <think>, <solve>,
    <latent_step>)
  * URLs, file paths (POSIX, Windows, relative-with-extension)
  * hex literals (0x...)
  * assembly-looking lines (mnemonic + operands, labels)

Restore verifies every placeholder is present exactly once and in
order; on any mismatch the ORIGINAL text is returned unchanged
(fail-safe: an untranslated answer beats corrupted code).

Backends:
  * PassthroughBackend -- identity (self-host/public default; the
    shielding pipeline still runs).
  * ArgosBackend -- offline Argos Translate, optional dependency,
    imported lazily with a clear error if absent.
  * WebBackend -- LibreTranslate-compatible HTTP endpoint, only ever
    called when an endpoint is explicitly configured.  There is no
    default public endpoint and no network call happens otherwise.

Language detection is a lightweight heuristic (script ranges +
stopword scoring), no dependencies.  English bypasses translation.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field

__all__ = [
    "Segment", "segment_text", "shield", "restore",
    "detect_language", "SUPPORTED_LANGUAGES",
    "PassthroughBackend", "ArgosBackend", "WebBackend",
    "Translator", "TranslatorError",
]

SUPPORTED_LANGUAGES = ("en", "es", "fr", "de", "pt", "it", "nl",
                       "ru", "zh", "ja", "ko", "ar", "hi")


class TranslatorError(RuntimeError):
    pass


# --------------------------------------------------------------------------
# Segmentation / shielding
# --------------------------------------------------------------------------

@dataclass
class Segment:
    kind: str  # "prose" | "protected"
    text: str


_ASM_MNEMONICS = (
    "mov|push|pop|call|jmp|je|jne|jz|jnz|ja|jb|jae|jbe|jg|jl|jge|jle|"
    "xor|add|sub|lea|ret|nop|cmp|test|shl|shr|sar|sal|and|or|inc|dec|"
    "mul|imul|div|idiv|syscall|int|hlt|leave|enter|xchg|neg|not|rol|ror|"
    "movzx|movsx|cdq|cqo|rep|loop|bound|cli|sti|in|out"
)
# An assembly-looking line: optional label, mnemonic, operand-ish rest
# (registers / hex / brackets / commas), or a bare label definition.
_ASM_LINE = re.compile(
    r"^[ \t]*(?:[A-Za-z_.$][\w.$]*:[ \t]*)?"
    r"(?:" + _ASM_MNEMONICS + r")\b[ \t]+[^\n]*$"
    r"|^[ \t]*[A-Za-z_.$][\w.$]*:[ \t]*(?:;[^\n]*)?$"
    r"|^[ \t]*(?:ret|nop|syscall|hlt|leave)[ \t]*(?:;[^\n]*)?$",
    re.IGNORECASE | re.MULTILINE)
_ASM_OPERAND_HINT = re.compile(
    r"%?[re]?[abcd]x\b|%?[re]?[sd]i\b|%?[re]?[sb]p\b|0x[0-9a-fA-F]+|"
    r"\[[^\]]*\]|^[ \t]*[A-Za-z_.$][\w.$]*:")

_TAG_NAMES = (r"calc|verify|cite|solve|think|latent_step|"
              r"fim_prefix|fim_middle|fim_suffix|fim_pad")
# Whole tagged block first (contents protected too), then bare tags.
_TAG_BLOCK = re.compile(
    r"<(" + _TAG_NAMES + r")>.*?</\1>", re.DOTALL)
_TAG = re.compile(r"</?(?:" + _TAG_NAMES + r")>")

_FENCE = re.compile(r"```[^\n]*\n.*?(?:```|\Z)|```[^\n]*```", re.DOTALL)
_INLINE_CODE = re.compile(r"`[^`\n]+`")
_URL = re.compile(r"https?://[^\s<>\"')\]]+|www\.[^\s<>\"')\]]+")
_WIN_PATH = re.compile(r"[A-Za-z]:\\[^\s<>\"']+")
_POSIX_PATH = re.compile(
    r"(?:~|\.{1,2})?/(?:[\w.\-]+/)+[\w.\-]*|"
    r"/(?:usr|home|etc|var|opt|tmp|bin|sbin|lib|root|mnt|media|proc|sys|dev)"
    r"(?:/[\w.\-]+)*")
_REL_PATH = re.compile(
    r"(?<![\w/])(?:[\w.\-]+/)+[\w.\-]+\."
    r"(?:py|js|ts|tsx|jsx|json|jsonl|md|txt|toml|yaml|yml|cfg|ini|sh|bat|"
    r"ps1|c|h|cpp|hpp|rs|go|java|html|css|gguf|bin|exe|dll|so|zip|gz)\b")
_FILENAME = re.compile(
    r"(?<![\w/])[\w\-]+\."
    r"(?:py|js|ts|tsx|jsx|json|jsonl|md|txt|toml|yaml|yml|cfg|ini|sh|bat|"
    r"ps1|c|h|cpp|hpp|rs|go|java|html|css|gguf|bin|exe|dll|so|zip|gz)\b")
_HEX = re.compile(r"\b0[xX][0-9a-fA-F]+\b")


def _json_span(text: str, start: int) -> int | None:
    """End index (exclusive) of a balanced, parseable JSON value at
    ``start``, or None.  Only objects/arrays count as protected."""
    if text[start] not in "{[":
        return None
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth == 0:
                candidate = text[start:i + 1]
                if len(candidate) < 2:
                    return None
                try:
                    json.loads(candidate)
                except (ValueError, RecursionError):
                    return None
                return i + 1
            if depth < 0:
                return None
    return None


def _protected_end(text: str, pos: int) -> int | None:
    """If a protected span starts at ``pos``, return its end index."""
    # Assembly lines only count at line start and need an operand hint
    # (so prose like "add the eggs, then stir" is not shielded).
    if pos == 0 or text[pos - 1] == "\n":
        m = _ASM_LINE.match(text, pos)
        if m and (_ASM_OPERAND_HINT.search(m.group(0)) or
                  re.fullmatch(r"[ \t]*(?:ret|nop|syscall|hlt|leave)"
                               r"[ \t]*(?:;[^\n]*)?", m.group(0),
                               re.IGNORECASE)):
            return m.end()
    for pattern in (_FENCE, _TAG_BLOCK, _TAG, _INLINE_CODE, _URL,
                    _WIN_PATH, _POSIX_PATH, _REL_PATH, _FILENAME, _HEX):
        m = pattern.match(text, pos)
        if m and m.end() > pos:
            end = m.end()
            if pattern in (_URL, _WIN_PATH, _POSIX_PATH):
                while end > pos and text[end - 1] in ".,;:!?":
                    end -= 1
            return end
    if text[pos] in "{[":
        return _json_span(text, pos)
    return None


def segment_text(text: str) -> list[Segment]:
    """Split text into prose / protected segments (lossless)."""
    segments: list[Segment] = []
    prose_start = 0
    pos = 0
    n = len(text)
    while pos < n:
        end = _protected_end(text, pos)
        if end is None:
            pos += 1
            continue
        if pos > prose_start:
            segments.append(Segment("prose", text[prose_start:pos]))
        segments.append(Segment("protected", text[pos:end]))
        pos = end
        prose_start = end
    if prose_start < n:
        segments.append(Segment("prose", text[prose_start:]))
    return segments


_PLACEHOLDER = "⟦CHIMERA_PROTECTED{salt}_{index}⟧"


def shield(text: str) -> tuple[str, list[str]]:
    """Replace protected spans with placeholders.

    Returns (shielded_text, spans).  The placeholder prefix is salted
    if the original text already contains it, so placeholders can
    never collide with user content.
    """
    salt = ""
    while "⟦CHIMERA_PROTECTED" + salt in text:
        salt += "X"
    spans: list[str] = []
    parts: list[str] = []
    for seg in segment_text(text):
        if seg.kind == "protected":
            parts.append(_PLACEHOLDER.format(salt=salt, index=len(spans)))
            spans.append(seg.text)
        else:
            parts.append(seg.text)
    return "".join(parts), spans


def _placeholder_pattern(salt: str) -> re.Pattern:
    return re.compile(r"⟦CHIMERA_PROTECTED" + re.escape(salt) + r"_(\d+)⟧")


def restore(shielded: str, spans: list[str],
            original: str | None = None) -> str:
    """Restore shielded spans with verification.

    Every placeholder must appear exactly once, in order.  On any
    mismatch (backend dropped, duplicated, reordered or mangled a
    placeholder) return ``original`` unchanged if given, else raise
    TranslatorError.  Code is never partially restored.
    """
    if not spans:
        return shielded
    # Recover the salt: try each candidate salt present and keep the
    # one whose placeholders form exactly 0..len(spans)-1 in order
    # (literal placeholder-looking user text must not confuse this).
    candidates = sorted({m.group(1) for m in re.finditer(
        r"⟦CHIMERA_PROTECTED(X*)_\d+⟧", shielded)}, key=len, reverse=True)
    pattern = found = None
    for salt in candidates or [""]:
        candidate_pattern = _placeholder_pattern(salt)
        candidate_found = [int(i) for i in
                           candidate_pattern.findall(shielded)]
        if candidate_found == list(range(len(spans))):
            pattern, found = candidate_pattern, candidate_found
            break
    if pattern is None:
        found = [int(i) for i in _placeholder_pattern("").findall(shielded)]
        if original is not None:
            return original
        raise TranslatorError(
            f"placeholder verification failed: expected "
            f"{list(range(len(spans)))}, found {found}")
    return pattern.sub(lambda mm: spans[int(mm.group(1))], shielded)


# --------------------------------------------------------------------------
# Language detection (heuristic, dependency-free)
# --------------------------------------------------------------------------

_STOPWORDS: dict[str, frozenset[str]] = {
    "en": frozenset("the of and a to in is you that it he was for on are "
                    "with as i his they be at one have this from or had "
                    "by words but what some we can out other were all "
                    "your when up use how said an each she".split()),
    "es": frozenset("el la de que y en un es se no te lo le da su por "
                    "son con para al del los las una como más pero sus "
                    "ya este sí porque esta entre cuando muy sin sobre "
                    "también me hasta hay donde quien desde todo nos".split()),
    "fr": frozenset("le la de des un une est et à il ne je pas que qui "
                    "dans ce en du elle au pour pas que vous par sur "
                    "faire plus dire me on mon lui nous très aussi "
                    "mais avec sans être avoir tout son ses aux".split()),
    "de": frozenset("der die und in den von zu mit sich des auf für ist "
                    "im dem nicht ein eine als auch es an werden aus er "
                    "hat dass sie nach wird bei einer um am sind noch "
                    "wie einem über einen so zum haben nur oder aber".split()),
    "pt": frozenset("o a de que e do da em um para é com não uma os no "
                    "se na por mais as dos como mas foi ao ele das tem "
                    "à seu sua ou ser quando muito há nos já está eu "
                    "também só pelo pela até isso ela entre era depois".split()),
    "it": frozenset("il di che e la per un in con del sono le i dei a "
                    "da non si più anche ma se ne come io questo quella "
                    "gli ci ha lo alle lui lei noi voi loro mio tuo "
                    "suo nostro essere avere fare dire potere volere".split()),
    "nl": frozenset("de het een van ik te dat die in een hij het niet "
                    "zijn is op aan met als voor had er maar om hem "
                    "door over ze bij ook tot je mij uit der daar haar "
                    "naar heb hoe heeft hebben deze aan mijn dit zo".split()),
}

_DIACRITIC_HINTS = [
    ("es", "ñ¿¡"), ("pt", "ãõ"), ("de", "ß"),
    ("fr", "çêëîïôûù"), ("nl", "ĳ"),
]

_SCRIPT_RANGES = [
    ("ja", ((0x3040, 0x30FF),)),                      # hiragana/katakana
    ("ko", ((0xAC00, 0xD7AF), (0x1100, 0x11FF))),     # hangul
    ("ar", ((0x0600, 0x06FF), (0x0750, 0x077F))),     # arabic
    ("hi", ((0x0900, 0x097F),)),                      # devanagari
    ("ru", ((0x0400, 0x04FF),)),                      # cyrillic
    ("zh", ((0x4E00, 0x9FFF), (0x3400, 0x4DBF))),     # han
]


def detect_language(text: str) -> tuple[str, float]:
    """Return (language_code, confidence 0..1).

    Script ranges decide non-Latin languages; Latin languages are
    scored by stopwords plus diacritic hints.  Returns ("und", 0.0)
    when there is nothing to go on.
    """
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return ("und", 0.0)
    total = len(letters)
    script_counts: dict[str, int] = {}
    for ch in letters:
        cp = ord(ch)
        for lang, ranges in _SCRIPT_RANGES:
            if any(lo <= cp <= hi for lo, hi in ranges):
                script_counts[lang] = script_counts.get(lang, 0) + 1
                break
    if script_counts:
        lang, count = max(script_counts.items(), key=lambda kv: kv[1])
        # Kana presence means Japanese even if kanji outnumber it.
        if "ja" in script_counts and lang == "zh":
            lang, count = "ja", script_counts["ja"] + count
        if count / total >= 0.3:
            return (lang, min(1.0, count / total + 0.2))

    words = re.findall(r"[a-zà-ÿ']+", text.lower())
    if not words:
        return ("und", 0.0)
    scores: dict[str, float] = {}
    for lang, stops in _STOPWORDS.items():
        scores[lang] = float(sum(1 for w in words if w in stops))
    lowered = text.lower()
    for lang, chars in _DIACRITIC_HINTS:
        scores[lang] = scores.get(lang, 0.0) + \
            2.0 * sum(lowered.count(c) for c in chars)
    best_lang, best = max(scores.items(), key=lambda kv: kv[1])
    if best <= 0:
        # No stopword evidence: short Latin text is most likely English
        # in this app, but say so with low confidence.
        return ("en", 0.25) if len(words) <= 6 else ("und", 0.0)
    second = sorted(scores.values(), reverse=True)[1] \
        if len(scores) > 1 else 0.0
    confidence = min(1.0, 0.35 + 0.65 * (best - second) / max(best, 1.0)
                     * min(1.0, best / 4.0))
    return (best_lang, confidence)


# --------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------

class PassthroughBackend:
    """Identity backend: shielding pipeline runs, prose unchanged."""

    name = "passthrough"

    def translate(self, text: str, source: str, target: str) -> str:
        return text


class ArgosBackend:
    """Offline Argos Translate (optional dependency, lazy import)."""

    name = "argos"

    def __init__(self) -> None:
        try:
            import argostranslate.translate  # noqa: F401
        except ImportError as exc:
            raise TranslatorError(
                "Argos Translate is not installed; install it with "
                "'pip install argostranslate' and download language "
                "packages, or use mode='passthrough' / mode='web'."
            ) from exc
        self._translate = argostranslate.translate

    def ensure_package(self, source: str, target: str) -> bool:
        """Download+install the Argos package for source->target if
        missing (explicit user-enabled offline mode only)."""
        installed = {lang.code for lang in
                     self._translate.get_installed_languages()}
        if source in installed and target in installed:
            return True
        try:
            import argostranslate.package as pkg
            pkg.update_package_index()
            available = pkg.get_available_packages()
            match = [a for a in available
                     if a.from_code == source and a.to_code == target]
            if not match:
                return False
            pkg.install_from_path(match[0].download())
            return True
        except Exception:
            return False

    def translate(self, text: str, source: str, target: str) -> str:
        installed = {lang.code for lang in
                     self._translate.get_installed_languages()}
        if source not in installed or target not in installed:
            if not self.ensure_package(source, target):
                raise TranslatorError(
                    f"Argos language package missing for "
                    f"{source}->{target} and auto-download failed "
                    f"(installed: {sorted(installed)}).")
        return self._translate.translate(text, source, target)


class WebBackend:
    """LibreTranslate-compatible HTTP backend.

    Only constructed with an explicit endpoint; nothing is called
    unless the user configured one.  POSTs JSON
    {"q": text, "source": src, "target": tgt, "format": "text"}
    and reads "translatedText" (also accepts "translation"/"text").
    """

    name = "web"

    def __init__(self, endpoint: str, api_key: str | None = None,
                 timeout: float = 30.0) -> None:
        if not endpoint or not endpoint.strip():
            raise TranslatorError(
                "WebBackend requires an explicitly configured endpoint; "
                "there is no default public translation endpoint.")
        self.endpoint = endpoint.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def translate(self, text: str, source: str, target: str) -> str:
        payload: dict = {"q": text, "source": source, "target": target,
                         "format": "text"}
        if self.api_key:
            payload["api_key"] = self.api_key
        req = urllib.request.Request(
            self.endpoint + "/translate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "User-Agent": "stanbeyond-looped-chimera-1b"},
            method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", "replace"))
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            raise TranslatorError(
                f"translation endpoint {self.endpoint} failed: {exc}"
            ) from exc
        for key in ("translatedText", "translation", "text"):
            if isinstance(data.get(key), str):
                return data[key]
        raise TranslatorError(
            f"unexpected translation response from {self.endpoint}: "
            f"{str(data)[:200]}")


# --------------------------------------------------------------------------
# Translator facade
# --------------------------------------------------------------------------

@dataclass
class Translator:
    """mode: "off" | "passthrough" | "offline" | "web".

    "off"           -- no translation, text returned untouched.
    "passthrough"   -- shielding pipeline with identity backend
                       (self-host/public default).
    "offline"       -- Argos Translate on-device.
    "web"           -- configured LibreTranslate-compatible endpoint
                       (endpoint= is required; never a public default).
    A custom backend object (with .translate(text, source, target))
    may be injected for testing or alternative engines.
    """

    mode: str = "passthrough"
    endpoint: str | None = None
    api_key: str | None = None
    backend: object | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.mode not in ("off", "passthrough", "offline", "web"):
            raise TranslatorError(f"unknown translator mode {self.mode!r}")
        if self.backend is None:
            if self.mode == "passthrough":
                self.backend = PassthroughBackend()
            elif self.mode == "offline":
                self.backend = ArgosBackend()
            elif self.mode == "web":
                if not self.endpoint:
                    raise TranslatorError(
                        "mode='web' requires endpoint=... (explicitly "
                        "configured); no public endpoint is used by "
                        "default.")
                self.backend = WebBackend(self.endpoint, self.api_key)

    # -- core ----------------------------------------------------------
    def translate(self, text: str, source: str, target: str) -> str:
        """Translate prose only; protected spans byte-identical."""
        if self.mode == "off" or not text or source == target:
            return text
        shielded, spans = shield(text)
        if not re.search(r"[^\W\d_]", shielded.replace(
                "⟦CHIMERA_PROTECTED", ""), re.UNICODE):
            return text  # nothing but code/numbers: nothing to translate
        translated = self.backend.translate(shielded, source, target)
        return restore(translated, spans, original=text)

    def translate_in(self, text: str) -> str:
        """User text (any language) -> English for the model."""
        if self.mode == "off" or not text:
            return text
        lang, _confidence = detect_language(text)
        if lang in ("en", "und"):
            return text  # English bypass
        return self.translate(text, lang, "en")

    def translate_out(self, text: str, target_lang: str) -> str:
        """Model output (English + code) -> user's language."""
        if self.mode == "off" or not text or target_lang in ("en", "und"):
            return text
        return self.translate(text, "en", target_lang)
