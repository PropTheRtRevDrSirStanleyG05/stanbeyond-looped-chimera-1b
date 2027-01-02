"""STANBEYOND Looped Chimera 1B.

Standalone ~1.09B-parameter / ~478M-active-per-sweep fully recurrent Chimera
MoE, adaptively looped, wrapped in the Pseudo-AI deterministic runtime
(minus its former 100M reasoning core -- this model replaces it).

Status: architecture + training/export code.  No trained weights ship with
this package, and no capability equivalence to larger models is claimed;
those figures from the design thread are targets/hypotheses to test once
trained.  See README.md and docs/ARCHITECTURE.md.

Pure-Python surface (no torch needed): config, tokenizer, pseudo_runtime,
dataset_discovery (unified base dataset auto-detection, v0.2.0).
Torch surface (lazy): model, trainer, decoding generation.
"""

from .config import ChimeraConfig, parameter_accounting, tiny_test_fixture
from .tokenizer import ByteHexTokenizer
from .pseudo_runtime import PseudoRuntime
from .dataset_discovery import DatasetDiscovery, discover as discover_dataset
from .central_executive import CentralExecutive
from .translator import Translator
from .plasticity import PlasticityController
from .weight_editor import auto_optimize, auto_run_post_training
from .kv_upgrades import refmem_refresh, ng_lora, pro_kv, calkv_compensate
from .oars_kv import oars_mask, quantize_kv

__version__ = "0.3.0"
__all__ = [
    "ChimeraConfig", "parameter_accounting", "tiny_test_fixture",
    "ByteHexTokenizer", "PseudoRuntime", "DatasetDiscovery",
    "discover_dataset", "CentralExecutive", "Translator",
    "PlasticityController", "__version__",
]

try:
    from .media_dit import MediaDiT, CausalVAE
except Exception:  # pragma: no cover
    MediaDiT = CausalVAE = None
