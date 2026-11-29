# Maslow v0.2 Scope — True Model (Built, Not Selected)

**Proposed:** 2026-11-29

## Objective
Replace scaffolding with a genuine tiny transformer we define and own in pure Candle. Budget-aware gate, residual tracking, structured refusal, and interchangeable brains remain unchanged. No pre-trained checkpoints.

## In Scope
- Custom decoder-style TinyTransformer for language specialist (embedding, transformer block with attention, LayerNorm + residual, FFN, lm_head). Random init via VarBuilder/VarMap.
- Same built-from-scratch pattern for planning specialist.
- Construction exclusive to MaslowGate under residual budget.
- Brain frameworks continue to route only through the gate.
- Updated end-to-end harness.
- Clean cargo build --release + cargo run.
- Tag: v0.2.0-true-model

## Out of Scope
- Full pretraining
- Loading external GGUF/safetensors/HF weights
- Additional domain brains
- Multi-GPU / WebGPU / distributed
- Production API
- Persistent extreme memory beyond in-memory

## Success Criteria
- Real Candle forward pass when gate selects specialist
- Brain switch changes active set
- Residual budget never negative
- Unused modules never constructed
- Clean release build

## Steps
1. Lock this scope
2. Complete attention block
3. Apply pattern to planning
4. Update harness
5. Verify build
6. Tag v0.2.0-true-model
