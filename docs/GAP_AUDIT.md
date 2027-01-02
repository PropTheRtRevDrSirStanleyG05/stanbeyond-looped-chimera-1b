# Gap audit + bug hunt (2027-01-01)
Fixed: diffusion used EOS as mask -> dedicated <mask>/<sim>/<tree_sim>
tokens; config accepted bogus generation_mode -> validated;
simulators/world-model orphaned -> verify_with_simulators in
pseudo_runtime + self-play hook in trainer; consolidation slow copy
reset to identity every turn -> persistent; API max_tokens unbounded
-> clamped 1..8192; synthetic traces dedupe-collapsed on identical
prompts -> per-case nonce, uniqueness tested.
Remaining known: no trained weights (Stanley's 3070), GPU throughput
unproven, recall threshold corpus-dependent, Argos package untested
live, latent/diffusion/plasticity benefits unmeasured.
