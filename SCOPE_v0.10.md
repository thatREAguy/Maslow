# Maslow v0.10.0 — Language Expansion Foundation

**Status:** locked. v0.9.4.7 remains the sole leading neural reader. No candidate is promoted in this lock. This is not a frontier claim and not a 99.4% result.

**Starts after:** v0.9.5.2. Grammar, ledger, and reconstruction paths stay weight-free for recognized cases. The neural reader activates only after grammar refusal and only as an unverified proposal.

## Overall lock principle

The 70,235-parameter v0.9.4.7 typed compiler (pointer weight 0.50) remains the baseline neural reader. All new work is non-weight paths or parallel candidates. Active parameters per task are tracked and kept in the hundreds of thousands to low millions range. The deterministic Maslow gate, residual budget, and explicit refusal remain primary. Hierarchy and residual budget take precedence over training volume.

## 1. Data

Synthetic compositional corpus generator expands beyond the closed color/sky set: multi-attribute templates, novel entity/relation/value combinations, multi-hop patterns.

Reconstructive skeleton format stores only entity, context, relation, and extreme outcome. Surface form is regenerated at inference and is never stored in full.

Deliverable: Expanded grammar coverage and ledger protocol. A measurable fraction of the new synthetic set is handled weight-free. The neural path is used only for true out-of-distribution cases.

Out of scope: scraped open web data.

## 2. Capacity under sparsity

v0.9.4.7 stays locked as the baseline reader.

The gate is extended to track and enforce residual budget in active-parameter terms.

Specialists (language upgrades, domain specialists) are loaded only through BrainFramework.required_specialists() plus gate.attempt().

Success criterion: measured active parameters per successful task remain within the target range on the new protocol. Residual budget never goes negative.

## 3. Architecture

Predictive next-token TinyTransformer remains the base language specialist. Candidates may vary width or depth; the baseline does not.

Typed/role-register semantic path remains an optional structured overlay.

At least two BrainFrameworks (for example Librarian and Doctor) are fully wired through the existing gate. They declare the specialists they need and compose only what the residual budget allows.

The gate continues to decompose complex queries into budget-gated sub-tasks where possible.

## 4. Training discipline

Parallel candidate training only, on the expanded synthetic set.

Promotion criteria (all must hold before any future promotion):
- Better compositional generalization score than v0.9.4.7
- Active parameters for equivalent tasks ≤ baseline or strictly justified and measured
- No regression on locked baseline metrics
- Residual budget never goes negative
- Refusal behavior preserved

Hierarchy and residual budget remain primary. Training volume is secondary.

## 5. Evaluation

New locked protocol covering:
- Compositional OOD (novel combinations)
- Length generalization
- Cross-brain transfer
- Refusal accuracy under budget constraints
- Active-parameter accounting per task

Deliverable: cargo test harness that reports these metrics. The protocol must pass with v0.9.4.7 still the leading reader and with no weight loading on recognized cases.

Frontier claims are out of scope until open benchmarks are added in a later lock.

## 6. Infrastructure

Laptop is sufficient for prototyping, small candidate training, and protocol tests. Server or cluster is required for larger specialist training.

CI must stay green and include checks for active-parameter and budget invariants.

No assumption of GPU availability in this lock.

## Implementation sequence

1. This SCOPE file.
2. Synthetic compositional corpus generator plus reconstructive skeleton format.
3. Extend gate and BrainFramework trait for active-parameter tracking and multi-specialist routing.
4. Parallel candidate training harness for language specialists (does not touch the locked v0.9.4.7 weights).
5. Evaluation harness for compositional, length, transfer, and refusal metrics.
6. Update MODEL_CARD.md and CHANGELOG.md noting that v0.9.4.7 remains the leading reader.

## Weak assumptions to stress-test

- Whether composition of many small specialists can produce useful generalization beyond the closed set.
- Fidelity of reconstructive memory once the skeleton space grows.
- Gate overhead remaining negligible as more brains are wired.
- Ability to keep active parameters low while improving compositional scores.

This lock expands the path toward broader language capability while preserving the existing sparsity, gate, refusal, and baseline-reader discipline.
