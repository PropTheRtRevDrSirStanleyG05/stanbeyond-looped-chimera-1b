"""STANBEYOND Looped Chimera 1B.

Standalone ~1.08B-parameter / ~532M-active-per-sweep fully recurrent Chimera
MoE, adaptively looped, wrapped in the Pseudo-AI deterministic runtime
(minus its former 100M reasoning core -- this model replaces it).

Status: architecture + training/export code.  No trained weights ship with
this package, and no capability equivalence to larger models is claimed;
those figures from the design thread are targets/hypotheses to test once
trained.  See README.md and docs/ARCHITECTURE.md.

Pure-Python surface (no torch needed): config, tokenizer, pseudo_runtime.
Torch surface (lazy): model, trainer, decoding generation.
"""

from .config import ChimeraConfig, parameter_accounting, tiny_test_fixture
from .tokenizer import ByteHexTokenizer
from .pseudo_runtime import PseudoRuntime

__version__ = "0.1.1"
__all__ = [
    "ChimeraConfig", "parameter_accounting", "tiny_test_fixture",
    "ByteHexTokenizer", "PseudoRuntime", "__version__",
]
