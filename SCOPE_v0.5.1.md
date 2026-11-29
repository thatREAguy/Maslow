# Maslow v0.5.1 — Experimental Methodology Corrections (LOCKED)

**Status:** LOCKED
**Goal:** Make the A/B/C/D comparison scientifically valid.

## Critical Corrections
1. Strategy parameter with real policies (A constant, B reduce, C increase, D hybrid)
2. Identical initial weights for every strategy
3. Separate training and evaluation data + deterministic argmax
4. Preserve AdamW optimizer state on learning-rate change
5. Correct corpus coverage and window indexing
6. Byte-correct autoregressive generation (Vec<u8>)
7. Full-logits checkpoint verification
8. Gate-aware construction where practical

## Notes
Architecture additions are permitted if they support the corrections.
Model size remains ~84.8k unless a clear methodological benefit is shown.

Implementation begun.
