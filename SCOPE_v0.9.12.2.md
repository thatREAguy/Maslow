# Maslow v0.9.12.2 — Contrast the operation

**Status:** locked. Same 70,235 parameters. No second memory store.

Command: `maslow.exe contrast`.

A failed lesson spends its steps and receives no checkpoint. It does not forbid another lesson. A successful lesson whose validation did not move is not repeated. Storing a fact, or acting on a checkpoint, still requires a successful commitment.

This command continues `maslow_v09121_reader.safetensors`. It does not train a new reader and does not replace the v0.9.11 reader, the v0.9.12 candidate, or that local checkpoint.

Each lesson pair is an assertion and a negation with the same entity, context, and value. Only the operation cue changes. `coal appears not black by sunset` is held out. Validation operation chooses the checkpoint. The checkpoint is kept only when that operation count rises and entity, context, and value do not fall. Held-out wording does not choose. No fact is stored.

A score is not a promotion.
