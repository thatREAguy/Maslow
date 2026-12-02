# Maslow v0.10.1 — Deployment Targets for Active Neural Scarcity

**Status:** locked as a persistent reference. Not achieved by this lock or by v0.10.0. v0.9.4.7 remains the sole leading neural reader. No candidate is promoted. This is not a measured result and not a frontier claim.

**Starts after:** v0.10.0. The language expansion protocol remains in force. This file records the hardware and quantization targets so they remain accessible across sessions.

## Overall principle

Build completely in pure Rust with Candle. Active neural scarcity (Maslow gate + residual budget) keeps peak RAM low by loading only the specialists required for the task. The rest stays dormant on external storage. INT4 quantization is required for any specialist intended to run under the targets below.

## Deployment targets

### Intermediate win (laptop + external drive)
- Total stored capacity: approximately 3 trillion parameters at INT4 (~1.5 TB, including modest scale overhead).
- Runtime active parameters: hundreds of thousands to low millions (INT4).
- Hardware: laptop loads only the active subset via the gate; the full set of dormant specialists, brains, and candidates resides on a 1.5 TB external drive.
- Success criterion: a usable system in which peak RAM is governed by the active subset, not the total capacity.

### Stretch target (phone + USB)
- Total stored capacity: approximately 16 billion parameters at INT4 (~8 GB).
- Runtime active parameters: hundreds of thousands to low millions (INT4).
- Hardware: minimal always-resident core on the phone; dormant specialists and knowledge on an external USB stick.
- This is capability-equivalence via extreme modularity, specialization, and reconstructive memory, not literal storage of 3 T parameters on 8 GB. The math shows pure INT4 of 3 T parameters is ~1.5 TB.

## Requirements that apply to both targets
- Pure Rust stack (Candle + control plane).
- INT4 quantization of loaded weights (Candle GGUF / quantized paths).
- On-demand loading of specialists from external storage under the existing gate and residual budget.
- Reconstructive semantic memory (skeletons + extreme outcomes only).
- Explicit refusal when residual budget is insufficient.
- Evaluation must report both total stored size and peak active parameters / RAM.

## What this lock does not claim
- That either target is achieved.
- That current testing numbers (70,235-parameter closed-domain reader) support the 3 T-equivalent extrapolation.
- That specialization and composition gains sufficient for the phone target have been measured.
- Promotion of any candidate past v0.9.4.7.

## Weak assumptions to stress-test
- Whether modular specialists + reconstructive memory can deliver capability far beyond a dense model of the same total stored size.
- Fidelity and loading latency of INT4 specialists from external storage.
- Gate overhead remaining negligible at larger scale.
- Ability to keep active parameters in the target range while expanding total capacity.

This file is a locked reference for the deployment vision. Implementation proceeds under the constraints of SCOPE_v0.10.0 and later locks. The leading reader remains v0.9.4.7 until an explicit future promotion criterion is met.
