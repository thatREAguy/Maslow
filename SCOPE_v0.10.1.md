# Maslow v0.10.1 — Long-term Deployment Targets

**Status:** locked as a persistent reference.  
**Date:** 2026-12-01  
**Leading reader:** v0.9.4.7 (70,235-parameter typed compiler) remains the sole leading neural reader. This lock does not promote any candidate and does not claim achievement of the targets.

## Purpose

This scope locks the long-term deployment vision so it remains accessible across sessions. It is not an implementation milestone for v0.10.1. The targets below are aspirational and must be validated by future measured results.

## Deployment Targets

### Intermediate win (laptop + external storage)
- A 3 trillion parameter model equivalent at INT4 occupies approximately 1.5 TB.
- Running from a laptop with the full capacity on an external drive, while the Maslow gate loads only a tiny active subset into RAM, is a clear and achievable absolute win.
- Active neural scarcity (gate + residual budget) keeps peak RAM low.

### Stretch target (phone + USB)
- Minimal local AI embedded on a cell phone.
- Rest of the system (dormant specialists, brains, candidates) housed on an external USB stick (~8 GB).
- 8 GB INT4 holds roughly 16 billion parameters total.
- Capability equivalence to a much larger dense model relies on extreme active sparsity, specialization, composition, and reconstructive memory.
- This is a long-term ideal, not a near-term claim.

## Hard Constraints

- Completely in Rust (Candle + control plane).
- INT4 quantization required for any specialist intended to run under these targets.
- Active parameters per task remain in the hundreds of thousands to low millions range.
- On-demand loading of specialists from external storage under the existing gate.
- Residual budget never goes negative; refusal is success when the budget is insufficient.

## Math and Caveats

- Literal storage of 3 T parameters at INT4 is ~1.5 TB, not 8 GB.
- Phone + 8 GB claim is capability-equivalence, not literal parameter storage. It requires large specialization and composition gains beyond typical MoE ratios and beyond current 70 k testing numbers.
- Current testing does not support these extrapolations. Future measurements must track total stored size, peak active parameters / RAM, quantization fidelity, and compositional scores.

## Out of Scope for This Lock

- Achieving the phone or 1.5 TB targets.
- Promoting any new reader.
- Claiming frontier quality or 3 T-equivalent capability.
- Replacing the deterministic gate with a learned router.

This scope exists so the deployment targets remain locked and referenceable across sessions while implementation continues under SCOPE_v0.10 and the locked leading reader.
