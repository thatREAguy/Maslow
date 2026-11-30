# Maslow v0.5.2 Scope Lock — Restoring the Sophisticated Gate

**Locked:** 2026-11-30

## Objective
Unify the neural specialists with a sophisticated computational gate. Restore the original design principles that were lost when the prototype moved to real Candle transformers.

## Critical Priorities (must complete)
1. **Persistent specialist ownership**
   - Gate retains `Option<LanguageSpecialist>` and `Option<PlanningSpecialist>`.
   - Specialists are constructed only once (or reloaded from checkpoint).
   - Learned weights survive across activations and brain switches.
   - No more `LanguageSpecialist::new()` on every request.

2. **Eliminate unauthorized specialist construction**
   - All construction and loading happens exclusively inside the gate after authorization.

3. **Restore hierarchical prerequisites**
   - Higher levels require lower levels to be activated first.
   - Planning (level 4) cannot run if Language (level 3) was requested but refused due to budget.

## High Priorities
4. Separate inference budget and learning budget.
5. Use `>=` for exact-budget allocation (or document an explicit reserve).
6. Account for failed execution costs (reserve before run, reconcile after).
7. Distinguish success, partial degradation, and structured refusal.
8. Verify identical starting weights when running controlled experiments.

## Medium Priorities
9. Restore extreme-outcome memory (snap only massive failures/successes).
10. Enable specialist-to-specialist communication (structured results / tensors, not independent string runs).

## Constraints (carried forward)
- Pure Rust + Candle
- Extreme size control
- Interchangeable brain frameworks still route through the gate
- Clean `cargo build --release` + `cargo run`

## Success Criteria
- A trained language specialist retains its weights across multiple gate activations.
- Requesting language + planning with insufficient budget for both does not activate planning alone.
- Residual budget never goes negative and correctly accounts for partial or failed runs.
- The v0.5.1 comparison results remain reproducible once weights are owned by the gate.
