# Layer organization (optimized, 2027-01-01)

Order inside each macro-block sweep, cheapest/most-local first so
expensive associative writes condition on already-filtered context:

1. Input injection (anchor) + AdaLN loop conditioning
2. LIV depthwise local filter -> State Matrix global decay (series)
3. Unified Delta Recurrence (DeltaNet+TTT+RMA+SuLoRA singular),
   conditioned on local/global output
4. ROSA exact lookup -> TITANS surprise memory bus + landmark score
5. JEPA + world-model transition head last (predicts next latent;
   blending into state update would collapse representation)
6. Pathway gate (4-way) -> residual
7. MoE channel mixing (1 shared + 8 routed top-2; LossSlice-sliced
   on passes 2+ under sparse supervision)
8. Internal Pseudo-AI organs every sweep (arithmetic/interval/
   probabilistic/grammar; uncertainty -> ACT halting)
9. ACT halting / ponder; loop 8-32 passes, state isolation after
   pass 1 (only pass 1 writes temporal memory)
10. Single NoPE sparse-attention ring (512 slots, BM25 injection)
    once after loops -- loops never multiply KV
11. Final norm, tied embedding head, grammar logit bias

Execution modes on same weights: causal AR (default), block
diffusion, AR+diffusion repair. Deterministic solvers, MoE and
attention stay separate stages. Training: Auto-Detect-Optimal ->
annealing (final 10%) -> verification GRPO/RLOO; LossSlice auto.
