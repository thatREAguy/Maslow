# Maslow v0.4 Scope — Experimental Validation

**Locked:** 2026-11-29

## Objective
Validate the native learning loop and the central architectural hypothesis of Maslow: that hierarchical selective activation can deliver comparable task performance using fewer computational resources. All experiments run on the custom TinyTransformer we own. The budget-aware gate remains the control plane.

## In Scope — Experiments
1. Save and reload learned weights (knowledge persistence)
2. Predict unseen token sequences (generalization)
3. Repeat training with different random seeds (reproducibility)
4. Measure training and inference separately (computational efficiency)
5. Pass language tensors into planning (inter-specialist communication)
6. Compare gated versus always-active models (value of the Maslow architecture)

## Constraints
- No external pre-trained weights
- Specialist construction exclusive to MaslowGate under residual budget
- Interchangeable brains route through the gate
- Clean cargo build --release + cargo run on IdeaPad
- Tag: v0.4.0-experimental-validation

## Out of Scope
- Large-scale pretraining
- New domain brains
- Production serving
- Multi-GPU / distributed

## Success Criteria
- All six experiments produce measurable results
- Gated vs always-active shows selective activation uses fewer resources while maintaining task viability
- Weights save and reload
- Generalization and reproducibility demonstrated
- Clean release build on IdeaPad

## Steps
1. Lock this scope ✓
2. Implement weight save/load verification
3. Add unseen-sequence evaluation
4. Add multi-seed reproducibility harness
5. Add timing measurements
6. Wire language → planning tensor handoff
7. Implement gated vs always-active comparison
8. Update harness and tag v0.4.0-experimental-validation
