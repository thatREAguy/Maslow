<!-- This document describes an earlier project phase. The language specialist is now a custom Candle TinyTransformer. The locked research record is in the SCOPE_v*.md files. The measured tip is v0.10.29; v0.10.30 locks that field score as the baseline and is not implemented. -->

# Next Phase: True Model Implementation

**Goal:** Build a genuine tiny transformer ourselves in pure Candle, rather than selecting or loading a pre-trained model.

## Principles (carried from v0.1)
- Still under the budget-aware Maslow gate
- Specialists constructed only when residual budget permits
- Interchangeable brain frameworks remain
- Extreme size control

## Immediate Work
- Language specialist becomes a real custom decoder-style transformer (embedding + attention + FFN blocks) built with candle-nn primitives.
- Weights initialized randomly (or from a minimal config) — we own the architecture.
- Planning specialist can follow the same pattern or share components.
