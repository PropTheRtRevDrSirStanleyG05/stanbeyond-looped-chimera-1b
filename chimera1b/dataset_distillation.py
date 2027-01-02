"""Dataset distillation / coreset for the unified dataset.

Per arXiv:2612.43762, distilled data do NOT replace the full set
at matched budget; they are a cheap first stage for search /
warmup.  So: select a representative coreset (per-bucket,
diversity + verified first) for fast iteration, then train on
the full unified dataset.  Consistency check included."""
from __future__ import annotations

import hashlib
import json


def distill_coreset(rows, keep_ratio: float = 0.1, seed: int = 0):
    """Per-bucket representative subset; verified rows first."""
    buckets: dict[str, list] = {}
    for row in rows:
        buckets.setdefault(row.get("bucket", "default"), []).append(row)
    kept = []
    for bucket, items in buckets.items():
        def key(row):
            digest = hashlib.sha256(
                (str(seed) + row.get("prompt", "")).encode()).hexdigest()
            return (0 if row.get("verified") else 1, digest)
        items_sorted = sorted(items, key=key)
        keep = max(1, int(len(items) * keep_ratio))
        kept.extend(items_sorted[:keep])
    return kept


def consistency_report(full_rows, distilled_rows) -> dict:
    """Bucket coverage consistency between full and distilled."""
    def shares(rows):
        counts: dict[str, int] = {}
        for r in rows:
            counts[r.get("bucket", "default")] = \
                counts.get(r.get("bucket", "default"), 0) + 1
        total = max(1, len(rows))
        return {k: v / total for k, v in counts.items()}
    full, dist = shares(full_rows), shares(distilled_rows)
    drift = {k: abs(full.get(k, 0) - dist.get(k, 0))
             for k in set(full) | set(dist)}
    return {"full_rows": len(full_rows),
            "distilled_rows": len(distilled_rows),
            "max_bucket_drift": max(drift.values(), default=0.0),
            "note": "Distilled = warmup/search stage; full dataset "
                    "remains the training set (arXiv:2612.43762)."}


__all__ = ["distill_coreset", "consistency_report"]
