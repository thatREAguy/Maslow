# Maslow v0.5 — Training Experiment Corrections

**Locked:** 2026-11-29

## Objective
Fix corpus coverage, make the learning-rate increase actually trigger, and provide a controlled comparison of four LR strategies. Stay inside the current ~84.8k model and the Maslow gate.

## In Scope
1. Full corpus coverage: rotate window start offset each epoch so every contiguous segment is trained.
2. Lower plateau threshold (80–100 steps) so LR increase is reliably triggered.
3. Controlled comparison harness for four strategies from identical initial weights:
   - A: Constant LR
   - B: Reduce LR on plateau
   - C: Increase LR on plateau
   - D: Bounded increase followed by gradual reduction
4. Simple evaluation metrics: average epoch loss, next-byte accuracy on a fixed window, reload match.

## Constraints
- All weights initialized and trained by us
- Specialist construction exclusive to the Maslow gate under residual budget
- Model size remains ~84.8k for these experiments
- Clean cargo build --release + cargo run

## Success Criteria
- LR increase is observed in at least one run
- Full corpus coverage (no fixed starting offset)
- Four strategies produce comparable reports
- Reload verification still passes
- Gate residual budget enforcement unchanged
