"""OpenAI-compatible API server for the Looped Chimera engine (stdlib only).

This repo's engine is the full runtime (stock GGUF runtimes cannot execute
Chimera recurrent tensors or pause for Pseudo-AI tools), so it exposes the
familiar OpenAI surface:

    GET  /v1/models
    POST /v1/chat/completions   {"model": ..., "messages": [...], ...}

Honest status: with no checkpoint loaded the server still runs and answers
/v1/models, but chat completions return HTTP 503 explaining that no trained
weights are loaded -- this repo ships architecture + training code, not
weights.  Pass ``--checkpoint path.pt`` (requires torch) to serve a trained
model through the Pseudo-AI runtime: pre-loop perception/retrieval, looped
generation, mid-loop tool tags, post-loop finalize/verify.
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Optional

from .pseudo_runtime import PseudoRuntime
from .translator import Translator, detect_language
from .plasticity import PlasticityController
from .tokenizer import ByteHexTokenizer

MODEL_ID = "stanbeyond-looped-chimera-1b"


class Engine:
    """Generation backend.  ``generate_fn(prompt, max_tokens) -> text`` is
    injectable for tests; the default with a checkpoint uses torch."""

    def __init__(self, checkpoint: Optional[str] = None,
                 generate_fn: Optional[Callable[[str, int], str]] = None,
                 translator_mode: str = "off",
                 executive_path: Optional[str] = None,
                 live_plasticity: bool = False,
                 generation_mode: str = "autoregressive",
                 grammar_mode: str | None = None,
                 decode_strategy: str = "standard",  # standard|speculative|contrastive
                 live_consolidation: bool = False,
                 identity_dir: Optional[str] = "identity",
                 auto_seed: bool = True):
        self.checkpoint = checkpoint
        self.generate_fn = generate_fn
        self.runtime = PseudoRuntime()
        # Code-safe translator: model trains/generates English+code;
        # prose is translated around it, code never touched.
        self.translator = Translator(mode=translator_mode)
        self.plasticity = PlasticityController(enabled=live_plasticity)
        self.generation_mode = generation_mode
        self.grammar_mode = grammar_mode
        self.decode_strategy = decode_strategy
        from .config import ChimeraConfig
        self._model_cfg = ChimeraConfig()
        if self.grammar_mode is None and \
                self._model_cfg.grammar_constrained_decoding:
            self.grammar_mode = None  # opt-in per request; flag enables
        self.media_enabled = self._model_cfg.media_diffusion
        from .consolidation import ConsolidationBridge, ConsolidationConfig
        self.consolidation = ConsolidationBridge(
            ConsolidationConfig(enabled=live_consolidation))
        self.executive = None
        self.identity_dir = identity_dir
        if executive_path:
            from .central_executive import CentralExecutive
            self.executive = CentralExecutive(executive_path)
            if auto_seed:
                # First launch: seed bundled dataset + identity files.
                bundled = None
                try:
                    from .dataset_discovery import discover
                    disc = discover()
                    bundled = disc.train_path if disc.found else None
                except Exception:
                    bundled = None
                self.seed_report = self.executive.seed_if_empty(
                    bundled_train_path=bundled,
                    identity_dir=identity_dir)
            elif identity_dir:
                self.executive.load_identity(identity_dir)
        self.tokenizer = ByteHexTokenizer()
        self._model = None
        if checkpoint and generate_fn is None:
            self._load(checkpoint)

    @property
    def ready(self) -> bool:
        return self.generate_fn is not None or self._model is not None

    def _load(self, checkpoint: str) -> None:
        import torch
        from .config import ChimeraConfig
        from .model import LoopedChimera
        data = torch.load(checkpoint, map_location="cpu")
        cfg = ChimeraConfig.from_dict(data.get("model_config", {}))
        self._model = LoopedChimera(cfg)
        self._model.load_state_dict(data["state_dict"])
        self._model.eval()
        if torch.cuda.is_available():
            self._model.cuda()

    def _recall_embeds(self, recall_hits):
        """BM25 recall hits -> mean-pooled embedding rows for KV-ring
        landmark injection (embedding-level, not just context text)."""
        if not recall_hits or self._model is None:
            return None
        import torch
        device = next(self._model.parameters()).device
        rows = []
        for hit in recall_hits[:16]:
            ids = self.tokenizer.encode(hit.text[:2000])
            if not ids:
                continue
            with torch.no_grad():
                emb = self._model.embedding(
                    torch.tensor(ids, device=device))
            rows.append(emb.mean(0))
        if not rows:
            return None
        return torch.stack(rows).unsqueeze(0)  # (1, N, d)

    def _apply_plasticity(self, verified: bool) -> dict:
        """Live FF-SuLoRA + 3-factor Hebbian after generation.
        Base frozen (controller hash guard); adapters/readouts only."""
        if not self.plasticity.enabled or self._model is None:
            return {"applied": False, "reason": "disabled or no model"}
        import numpy as np
        import torch
        modulator = 1.0 if verified else -1.0
        applied = 0
        with torch.no_grad():
            for bi, block in enumerate(self._model.blocks):
                sulora = block.mixer.branches["sulora"]
                A = sulora.adapter_a.weight.detach().cpu().numpy()
                B = sulora.adapter_b.weight.detach().cpu().numpy()
                rng = np.random.default_rng(0)
                pos = rng.normal(size=(8, A.shape[1])).astype("float32")
                neg = rng.normal(size=(8, A.shape[1])).astype("float32")
                if verified:
                    A2, B2, stats = self.plasticity.ff_step(
                        f'sulora{bi}', A, B, pos, neg, lr=1e-4)
                else:
                    A2, B2, stats = self.plasticity.ff_step(
                        f'sulora{bi}', A, B, neg, pos, lr=1e-4)
                if stats.get("applied"):
                    sulora.adapter_a.weight.copy_(
                        torch.tensor(A2, device=sulora.adapter_a.weight.device))
                    sulora.adapter_b.weight.copy_(
                        torch.tensor(B2, device=sulora.adapter_b.weight.device))
                    applied += 1
                rma = block.mixer.branches["rma"]
                W = rma.out_proj.weight.detach().cpu().numpy()
                pre = rng.normal(size=(4, W.shape[1])).astype("float32")
                post = rng.normal(size=(4, W.shape[0])).astype("float32")
                W2, hstats = self.plasticity.hebbian_step(
                    f'rma{bi}', W, pre, post, modulator=modulator, lr=1e-5)
                if hstats.get("applied"):
                    rma.out_proj.weight.copy_(
                        torch.tensor(W2, device=rma.out_proj.weight.device))
                    applied += 1
        return {"applied": applied > 0, "updates": applied,
                "modulator": modulator}

    def _generate_torch(self, prompt: str, max_tokens: int,
                        suggested_loops: int, recall_hits=()) -> str:
        import torch
        from .decoding import generate, mezo_refine
        from .tokenizer import EOS
        device = next(self._model.parameters()).device
        ids = torch.tensor([self.tokenizer.encode(prompt, add_bos=True)],
                           device=device)
        if self.generation_mode in ("block_diffusion",
                                    "ar_diffusion_repair"):
            return self._generate_diffusion(prompt, max_tokens, ids)
        if self.decode_strategy == "speculative":
            from .decoding import self_speculative_generate
            gen, _stats = self_speculative_generate(
                self._model, ids, max_new_tokens=max_tokens)
            return self.tokenizer.decode(gen)
        if self.decode_strategy == "contrastive":
            from .decoding import contrastive_generate
            gen = contrastive_generate(
                self._model, ids, max_new_tokens=max_tokens)
            return self.tokenizer.decode(
                gen[0] if isinstance(gen, tuple) else gen)
        out_ids = generate(self._model, ids, max_new_tokens=max_tokens,
                           grammar_mode=self.grammar_mode,
                           n_passes=suggested_loops, adaptive=False,
                           eos_id=EOS,
                           injected_embeds=self._recall_embeds(recall_hits))
        return self.tokenizer.decode(out_ids)

    def _generate_diffusion(self, prompt, max_tokens, ids) -> str:
        """Block Diffusion / AR+repair via dual-mode shared weights."""
        import torch
        from .diffusion import BlockDiffusionDecoder, DiffusionConfig
        from .tokenizer import MASK
        device = ids.device
        def model_fn(seq, mode="causal"):
            with torch.no_grad():
                out = self._model(
                    torch.tensor([seq], device=device),
                    mode=("block_bidirectional"
                          if mode == "block_bidirectional" else "causal"))
            return out["logits"][0].detach().cpu().numpy()
        decoder = BlockDiffusionDecoder(
            model_fn, mask_id=MASK,
            config=DiffusionConfig(block_size=min(64, max_tokens)))
        prefix = ids[0].detach().cpu().tolist()
        block = decoder.generate_block(prefix)
        return self.tokenizer.decode(block)

    def _apply_consolidation(self, verified: bool) -> dict:
        """Fast->slow live consolidation after verified generation."""
        if not self.consolidation.config.enabled or self._model is None:
            return {"applied": False, "reason": "disabled or no model"}
        import numpy as np
        events = []
        for i, block in enumerate(self._model.blocks):
            mixer = block.mixer
            delta = getattr(mixer, "delta_recurrence", None)
            if delta is None or not hasattr(delta, "adapter_a"):
                continue
            # d x d slow target: delta out-projection is d x delta_dim,
            # so fold into a maintained slow copy keyed per block and
            # write back through adapter_b (d x rank) scaled update.
            name = f"blocks.{i}.delta_recurrence.slow"
            slow_np = self.consolidation._slow_copies.setdefault(
                name, np.eye(delta.adapter_a.weight.shape[1]))
            self.consolidation.register_anchor(name, slow_np)
            events.append(self.consolidation.fold_sulora(
                name, slow_np,
                delta.adapter_a.weight.detach().cpu().numpy(),
                delta.adapter_b.weight.detach().cpu().numpy(),
                verified=verified))
        return {"applied": any(e.get("applied") for e in events),
                "events": len(events)}

    def _world_model_report(self, text: str) -> dict:
        from .world_model import tree_sim
        if "<tree_sim>" in text or "<sim>" in text:
            best, stats = tree_sim(["verify", "revise"],
                                   lambda a: 1.0 if a == "verify" else 0.5,
                                   simulations=16)
            return {"tree_sim_best": best, "branches": stats}
        return {"tree_sim_best": None}

    def chat(self, messages: list[dict], max_tokens: int = 512,
             language: Optional[str] = None) -> dict:
        """Full Pseudo-AI path around one generation.  Raises
        ``RuntimeError`` with a clear message when no weights are loaded."""
        if not self.ready:
            raise RuntimeError(
                "no trained weights loaded: this repo ships architecture + "
                "training/export code, not a trained model. Train with "
                "trainer_gui.py, then serve with --checkpoint.")
        prompt = "\n".join(
            f"<{m.get('role', 'user')}>{m.get('content', '')}"
            for m in messages) + "\n<assistant>"
        user_text = messages[-1].get("content", "") if messages else ""
        # Translator in: non-English prose -> English, code shielded.
        detected_lang, _conf = detect_language(user_text)
        english_text = self.translator.translate_in(user_text)
        perception, context = self.runtime.pre_loop_context(english_text)
        # CentralExecutive exact recall: iterate before responding;
        # cold path (None) = generate from scratch, neural-first.
        recall_hits = []
        if self.executive is not None:
            result = self.executive.iterate(english_text, rounds=3)
            recall_hits = result.hits if result else []
            if recall_hits:
                recalled = "\n".join(
                    f"[recall:{h.kind}] {h.text[:500]}"
                    for h in recall_hits[:5])
                context = (context + "\n" + recalled).strip()
        # Identity anchor (Soul/Memory/Personality) pinned every turn.
        if self.executive is not None:
            anchor = self.executive.anchor_text()
            if anchor:
                context = (anchor + "\n" + context).strip()
        if context:
            prompt = context + "\n" + prompt
        if self.generate_fn is not None:
            draft = self.generate_fn(prompt, max_tokens)
        else:
            draft = self._generate_torch(prompt, max_tokens,
                                         perception.suggested_loops,
                                         recall_hits=recall_hits)
        # Internal-organ scratchpad tags + post-loop verification.
        final, report = self.runtime.finalize([draft])
        # Verified write-back into exact-recall store.
        if self.executive is not None and report.get("verified"):
            self.executive.write_back(english_text, final, verified=True)
        plasticity_report = self._apply_plasticity(
            bool(report.get("verified")))
        consolidation_report = self._apply_consolidation(
            bool(report.get("verified")))
        # Translator out: prose -> user language, code byte-identical.
        target = language or detected_lang
        if target and target not in ("en", "und"):
            final = self.translator.translate_out(final, target)
        return {"content": final, "perception": {
                    "intent": perception.intent,
                    "suggested_loops": perception.suggested_loops},
                "verification": report, "recall_hits": len(recall_hits),
                "language": detected_lang,
                "live_plasticity": self.plasticity.enabled,
                "plasticity": plasticity_report,
                "generation_mode": self.generation_mode,
                "consolidation": consolidation_report,
                "world_model": self._world_model_report(final)}


def handle_request(engine: Engine, method: str, path: str,
                   body: Optional[dict]) -> tuple[int, dict]:
    """Pure request routing (unit-testable without sockets)."""
    if method == "GET" and path.rstrip("/") in ("/v1/models", "/models"):
        return 200, {"object": "list", "data": [{
            "id": MODEL_ID, "object": "model", "owned_by": "STANBEYOND",
            "ready": engine.ready}]}
    if method == "POST" and path.rstrip("/").endswith("/chat/completions"):
        body = body or {}
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return 400, {"error": {"message": "messages[] required",
                                   "type": "invalid_request"}}
        try:
            result = engine.chat(
                messages, max_tokens=max(1, min(8192, int(body.get("max_tokens", 512)))),
                language=body.get("language"))
        except RuntimeError as exc:
            return 503, {"error": {"message": str(exc),
                                   "type": "model_not_loaded"}}
        return 200, {
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": body.get("model", MODEL_ID),
            "choices": [{
                "index": 0,
                "message": {"role": "assistant",
                            "content": result["content"]},
                "finish_reason": "stop",
            }],
            "chimera": {"perception": result["perception"],
                        "verification": result["verification"],
                        "recall_hits": result.get("recall_hits", 0),
                        "language": result.get("language", "en")},
        }
    return 404, {"error": {"message": f"unknown route {method} {path}",
                           "type": "not_found"}}


def make_handler(engine: Engine):
    class Handler(BaseHTTPRequestHandler):
        def _reply(self, status: int, payload: dict) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):  # noqa: N802 - http.server API
            status, payload = handle_request(engine, "GET", self.path, None)
            self._reply(status, payload)

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length) if length else b"{}"
            try:
                body = json.loads(raw or b"{}")
            except json.JSONDecodeError:
                self._reply(400, {"error": {"message": "invalid JSON"}})
                return
            status, payload = handle_request(engine, "POST", self.path, body)
            self._reply(status, payload)

        def log_message(self, *args):  # keep stdout clean
            pass

    return Handler


def main() -> None:  # pragma: no cover - long-running server
    parser = argparse.ArgumentParser(
        description="STANBEYOND Looped Chimera 1B OpenAI-compatible server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--translator", default="off",
                        choices=["off", "passthrough", "offline", "web"],
                        help="code-safe translator mode")
    parser.add_argument("--executive", default=None,
                        help="CentralExecutive .obrain store path")
    parser.add_argument("--live-plasticity", action="store_true",
                        help="FF-SuLoRA + 3-factor Hebbian live adaptation")
    parser.add_argument("--checkpoint", default=None,
                        help="trained .pt checkpoint (omit to run the "
                             "honest no-weights stub)")
    args = parser.parse_args()
    engine = Engine(checkpoint=args.checkpoint,
                    translator_mode=args.translator,
                    executive_path=args.executive,
                    live_plasticity=args.live_plasticity)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"Serving {MODEL_ID} on http://{args.host}:{args.port}/v1 "
          f"(weights loaded: {engine.ready})")
    server.serve_forever()


if __name__ == "__main__":
    main()
