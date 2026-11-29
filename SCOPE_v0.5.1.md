# Maslow v0.5.1 — Experimental Methodology Corrections

**Locked:** 2026-11-29

## Objective
Make the A/B/C/D learning-rate comparison scientifically valid by correcting experimental methodology while keeping the ~84.8k model.

## In Scope
1. Distinct scheduler policies (A constant, B reduce, C increase, D hybrid)
2. Identical initial weights for every strategy
3. Separate training and evaluation data
4. Correct corpus coverage (continuous modular windows)
5. Byte-correct generation (Vec<u8>)
6. Deterministic argmax evaluation
7. Stronger checkpoint verification (full logits)
8. Preserve AdamW state on LR change where possible

## Constraints
- Model size remains ~84.8k for this phase
- Specialist construction under the gate where practical
- All weights trained by us
- Tag: v0.5.1-methodology
