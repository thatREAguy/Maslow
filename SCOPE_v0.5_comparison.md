# Maslow v0.5 — Controlled Learning-Rate Comparison

**Locked:** 2026-11-29

## Objective
Run a controlled comparison of four learning-rate strategies from identical initial conditions to determine whether adaptive interventions provide a genuine advantage.

## Strategies
- A: Constant LR 0.001
- B: Reduce on plateau (0.001 → 0.0005)
- C: Increase on plateau (0.001 → 0.002)
- D: Bounded increase then reduction (0.001 → 0.002 → 0.001)

## Protocol
- Identical initial weights (same seed)
- Identical corpus
- Identical number of optimization steps
- Identical evaluation windows

## Metrics for each
- Final training loss and average epoch loss
- Held-out next-byte accuracy
- Elapsed time
- Generation sample
- Whether intervention triggered
- Reload match

## Constraints
- Model size remains ~84.8k
- Specialist construction exclusive to the Maslow gate under residual budget
- All weights trained by us
- Clean cargo build --release + cargo run

## Success Criteria
- All four strategies complete from the same starting point
- Metrics are reported side-by-side
- Gate residual budget enforcement remains intact
