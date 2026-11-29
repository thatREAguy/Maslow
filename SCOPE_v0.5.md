# Maslow v0.5 Scope — LOCKED: Actual Language Learning & Generation

**Status:** Locked. Implementation begun.

## Objective
Move from architectural correctness to demonstrated language capability on the custom 84.8k-parameter causal byte-level transformer. Real text, actual predictions, persistence. Gate remains the control plane.

## Clarified Constraints
- All weights initialized and trained by us (no external pre-trained checkpoints of any kind)
- Specialist construction remains exclusive to the Maslow gate under residual budget
- Current ~84.8k parameter size is for development and testing only; deliberate scaling is deferred
- Clean cargo build --release + cargo run on the IdeaPad
- Tag: v0.5.0-language-learning

## In Scope (High Priority)
1. Real-text next-byte cross-entropy training (replace synthetic sequences)
2. Actual next-byte token predictions (argmax from final position) + short autoregressive generation
3. Weight save/load restored and verified
4. Explicit Randn initialization for token and positional embeddings
5. max_seq stored and enforced (context discipline)
6. Minimal validation suite (embedding differentiation, training convergence, persistence, generation example)

## Success Criteria
- Training uses real text and loss decreases
- Inference returns an actual predicted next byte
- Weights save and reload with matching outputs
- Embeddings randomly initialized
- Context respects max_seq
- Gate residual budget and brain refusal remain intact
- Clean release build and harness

**Locked.** Implementation started.
