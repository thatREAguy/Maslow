# Next Phase: True Custom Model (post v0.1.0-scope-lock)

## Goal
Implement a true model we build ourselves, not selecting or loading a pre-trained one.

## Scope for this phase
- Build a minimal but genuine decoder-only transformer from scratch in Candle.
- Components: token embedding, positional encoding (or learned), multi-head causal attention, FFN, residual + LayerNorm, lm_head.
- Use it as the LanguageSpecialist (planning can follow or share the core).
- Construction remains exclusive to the Maslow gate under residual budget.
- No external model weights; weights are initialized in code (or later trained).
- Keep the interchangeable brain frameworks and budget-aware gating.

## Success criteria
- Language specialist runs a real forward pass through the built transformer.
- Gate still controls activation and residual budget.
- Builds cleanly on the IdeaPad with cargo build --release.
- End-to-end harness continues to demonstrate selective activation.

## Out of scope for this phase
- Full training loop (can be next).
- Large parameter counts.
- Serving layer.
- Additional domain brains beyond the existing three.
