# Maslow v0.5 Scope — Actual Language Learning & Generation

**Locked:** 2026-11-29

## Objective
Move from architectural correctness to demonstrated language capability. Replace synthetic sequences with real text, produce actual next-byte predictions, restore weight persistence, and explicitly initialize embeddings. The ~84.8k-parameter causal byte-level transformer and the budget-aware gate remain the foundation. Scaling is deferred.

## In Scope
1. Real-text training (actual UTF-8 text samples, next-byte cross-entropy)
2. Actual token predictions (argmax next-byte from final position logits; short autoregressive generation)
3. Weight persistence restored (save/load on the new architecture; verify reload)
4. Explicit embedding initialization (Init::Randn mean=0.0 stdev=0.02)
5. Context length discipline (max_seq field; .take(max_seq))
6. Minimal validation suite (embedding differentiation, training convergence on fixed text, persistence check, one generation example)

## Constraints
- All weights initialized and trained by us (no external checkpoints)
- Specialist construction remains exclusive to the Maslow gate under residual budget
- Current model size (~84.8k) is for development and testing only; scaling deferred
- Clean cargo build --release + cargo run on the IdeaPad
- Tag: v0.5.0-language-learning

## Success Criteria
- Training uses real text and loss decreases
- Inference returns an actual predicted next byte
- Weights save and reload with matching outputs
- Embeddings randomly initialized
- Context respects max_seq
- Gate residual budget and brain refusal remain intact
