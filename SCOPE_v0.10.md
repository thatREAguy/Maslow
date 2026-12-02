# Maslow v0.10 — Language Generalization Expansion Foundation

**Status:** locked.  
**Date:** 2026-12-01  
**Leading reader:** v0.9.4.7 (70,235-parameter typed compiler, pointer weight 0.50) remains the sole leading neural reader. This lock does not promote any candidate.

## Overall Lock Principle

v0.9.4.7 remains the sole leading neural reader. All new work is either non-weight paths (grammar, ledger, reconstruction) or parallel candidates. No candidate is promoted unless it meets explicit criteria that beat the locked baseline without increasing active parameters or collapsing existing metrics. Active parameters per task stay in the hundreds-of-thousands to low-millions range. Deterministic Maslow gate, residual budget, and refusal remain primary. This is not a frontier-quality claim and not a 99.4% result.

## 1. Data

- Build a synthetic compositional corpus generator that expands beyond the color/sky set: multi-attribute templates, novel entity/relation/value combinations, multi-hop patterns.
- Define and implement the reconstructive skeleton format (entity, context, relation, extreme outcome only). Surface form is regenerated at inference, never stored in full.
- Deliverable: Expanded grammar coverage + ledger protocol that handles a measurable fraction of the new set weight-free. Neural path only for true out-of-distribution cases.
- Out of scope for this lock: scraped open web data.

## 2. Capacity under sparsity

- Keep v0.9.4.7 locked as the baseline reader.
- Extend the gate to track and enforce residual budget in active-parameter terms.
- Specialists (language upgrades, domain specialists) are loaded only through `BrainFramework.required_specialists()` + `gate.attempt()`.
- Success criterion: measured active parameters per successful task remain within the target range on the new protocol.

## 3. Architecture

- Predictive next-token TinyTransformer stays the base language specialist (candidates may vary width/depth; baseline does not).
- Typed/role-register semantic path remains an optional structured overlay.
- Fully wire 2–3 BrainFrameworks (e.g., Librarian, Doctor, one additional) through the existing gate so they declare and compose only the specialists the residual budget allows.
- Gate continues to decompose complex queries into budget-gated sub-tasks where possible.

## 4. Training discipline

- Parallel candidate training only, on the expanded synthetic set.
- Promotion criteria (all must hold):
  - Better compositional generalization score than v0.9.4.7
  - Active parameters for equivalent tasks ≤ baseline or strictly justified and measured
  - No regression on locked baseline metrics
  - Residual budget never goes negative
  - Refusal behavior preserved
- Hierarchy + residual budget remain primary; training volume is secondary.

## 5. Evaluation

- New locked protocol covering:
  - Compositional OOD (novel combinations)
  - Length generalization
  - Cross-brain transfer
  - Refusal accuracy under budget constraints
  - Active-parameter accounting per task
- Deliverable: `cargo test` harness that reports these metrics. Protocol must pass with v0.9.4.7 still the leading reader.
- Frontier claims are out of scope until open benchmarks are added in a later lock.

## 6. Infrastructure

- Document the split: laptop for prototyping, small candidate training, and protocol tests; server/cluster required for larger specialist training.
- CI must stay green and include checks for active-parameter and budget invariants.
- No assumption of GPU availability in the current lock.

## Implementation sequence (next commits)

1. This SCOPE lock.
2. Add synthetic compositional corpus generator + reconstructive skeleton format.
3. Extend gate and BrainFramework trait for active-parameter tracking and multi-specialist routing.
4. Add parallel candidate training harness for language specialists (does not touch the locked v0.9.4.7 weights).
5. Add the evaluation harness for compositional, length, transfer, and refusal metrics.
6. Update MODEL_CARD.md and CHANGELOG.md noting that v0.9.4.7 remains the leading reader.

## Weak assumptions to stress-test during implementation

- Whether composition of many small specialists can produce useful generalization beyond the closed set.
- Fidelity of reconstructive memory once the skeleton space grows.
- Gate overhead remaining negligible as more brains are wired.
- Ability to keep active parameters low while improving compositional scores.

## Out of Scope

- Promoting any new reader as the leading reader.
- Full open-domain pretraining or trillion-token data.
- Claiming frontier quality.
- Replacing the deterministic Maslow gate with a learned router.
- Quantization (remains a possible future optimization).
