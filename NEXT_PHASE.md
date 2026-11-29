# Maslow Next Phase — True Model

**Started:** 2026-11-29  
**After:** v0.1.0-scope-lock

## Goal
Replace specialist stubs with a true (tiny) Candle transformer that performs real forward passes and token-level computation, while preserving:
- Budget-aware Maslow gate as the single activation point
- Interchangeable brain frameworks that declare required levels
- Residual budget enforcement and structured refusal

## Immediate Work
1. Language specialist: real embedding + small transformer block + lm_head (Candle nn).
2. Planning specialist: real sequential module.
3. Gate remains the only constructor.
4. End-to-end harness continues to demonstrate selective activation.

## Still Out of Scope
- Full-scale pretraining
- Large GGUF model downloads by default
- Production serving
