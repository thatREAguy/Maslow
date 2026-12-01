# Maslow v0.9.9 — Stage-1 reader

**Status:** locked. Command: `maslow.exe reader`.

**Starts after:** v0.9.8.1. The join pathway is confirmed. v0.9.4.7 stays the leading reader.

## What this experiment asks

The same 70,235-parameter block, at pointer weight 0.50, reads unfamiliar wording. The target is the structural record: operation, entity, context, and value. The wording is not in the structural grammar.

Stage 1 is sentence role, intent, and structure. The closed grid is the corpus. One thousand train sentences is the floor, not a capability claim. Sunset wording of the training forms is validation. Two forms never appear in training or validation. That held-out score does not choose the seed.

## What this experiment does not do

- It does not add parameters.
- It does not write a fact, a joined sentence, or a structures file.
- It does not open the ledger or load `maslow_language.safetensors`.
- It does not replace v0.9.4.7. A score on a new corpus is not a promotion.
- It does not start the 10,000-sentence stage.

## Files

`maslow.exe reader` writes `maslow_v099_experience.json` and `maslow_v099_<seed>_val.safetensors`.
