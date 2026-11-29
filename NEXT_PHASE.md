# Maslow Next Phase — True Model Implementation

**Beyond v0.1.0-scope-lock**

## Goal
Replace structured stubs with a real tiny quantized Candle transformer for the language specialist (and planning where feasible), while preserving:
- Budget-aware Maslow gate as the sole constructor
- Residual budget enforcement
- Interchangeable brain frameworks

## Immediate Steps
1. Place a small GGUF (e.g. SmolLM2-135M-Q4 or tiny-mistral) in `models/`
2. Complete the load path in `language.rs` using `candle_transformers::models::quantized_*`
3. Wire tokenizer + generation loop
4. Keep gate.attempt as the only place specialists are constructed
5. Update cost estimates for real model size

## Constraints
- Active footprint still controlled by residual budget
- No specialist loads unless gate permits
- Pure Rust / Candle only
