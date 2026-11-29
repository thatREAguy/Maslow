# Maslow v0.4 Scope — Experimental Validation

**Locked:** 2026-11-29

## Objective
Validate the native learning loop and the central architectural hypothesis of Maslow: hierarchical selective activation can deliver comparable task performance using fewer computational resources. All experiments on the custom TinyTransformer we own. Budget-aware gate remains the control plane.

## In Scope — Experiments
1. Save and reload learned weights (knowledge persistence)
2. Predict unseen token sequences (generalization)
3. Repeat training with different random seeds (reproducibility)
4. Measure training and inference separately (computational efficiency)
5. Pass language tensors into planning (inter-specialist communication)
6. Compare gated versus always-active models (value of the Maslow architecture)

## Constraints
- No external pre-trained weights
- Specialist construction exclusive to the Maslow gate under residual budget
- Interchangeable brains continue to route through the gate
- Clean cargo build --release + cargo run
- Tag: v0.4.0-experimental-validation

## Out of Scope
- Large-scale pretraining
- New domain brains
- Production serving
- Multi-GPU

## Success Criteria
- All six experiments produce measurable results
- Gated vs always-active shows selective activation uses fewer resources while maintaining viability
- Weights can be saved and reloaded
- Generalization and reproducibility demonstrated
- Clean release build on the IdeaPad
