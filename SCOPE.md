# Maslow v0.1 Scope Lock

**Locked Date:** 2026-11-29

**Implementation note:** The networks in this repository use FP32. Quantization remains a possible future optimization, not a current property of the model.

## In Scope
- Budget-aware Maslow hierarchical gate with residual tracking, structured refusal, extreme-outcome memory
- Two Candle specialists: language/memory and planning (tiny; implemented in FP32)
- BrainFramework trait + three domain brains (Doctor, Lawyer, Librarian)
- End-to-end: gate selects → specialists load/run → result + optional snap
- Single pure-Rust binary

## Out of Scope for v0.1
- Full pretraining
- Additional domain brains
- Multi-GPU / WebGPU
- Production API layer

## Success Criteria
- Active footprint controlled by residual budget
- Switching brains changes loaded specialists
- No specialist runs unless selected by gate
- Clean cargo build --release
