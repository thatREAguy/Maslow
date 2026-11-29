# Maslow v0.2 Scope — True Model (Built, Not Selected)

**Locked:** 2026-11-29

## Objective
Replace scaffolding with a genuine tiny transformer we define and own in pure Candle. Budget-aware gate, residual tracking, structured refusal, and interchangeable brains remain as in v0.1. No pre-trained checkpoints.

## In Scope
- Custom decoder-style TinyTransformer for language specialist (embedding, attention block, LayerNorm, residual, FFN, lm_head)
- Same built-from-scratch pattern for planning specialist
- Construction exclusive to MaslowGate under residual budget
- Brain frameworks route only through the gate
- Updated end-to-end harness
- Clean cargo build --release
- Tag: v0.2.0-true-model

## Out of Scope
- Full pretraining
- Loading external weights (GGUF/safetensors/HF)
- Additional domain brains
- Multi-GPU / WebGPU
- Production API
- Persistent memory store beyond in-memory

## Success Criteria
- Real Candle transformer forward pass on language specialist when gate selects it
- Planning specialist uses related built module
- Brain switch changes active set
- Residual budget never negative; unused modules never constructed
- cargo build --release succeeds
