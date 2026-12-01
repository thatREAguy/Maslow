# Maslow v0.9.11.1 — Committed reader

**Status:** locked. No new transformer, parameter count, or memory store.

The role reader is still 70,235 parameters, pointer weight 0.50. A checkpoint is accepted only when its tensors load, its shapes match, and the gate's experience id matches the file. Training writes a partial file. The final file is replaced only when that record is committed. A crash does not leave a partial file that the next run will trust.

Structural recall does not open the checkpoint. An assertion is the only reading that can be stored, and only after the existing record check. A query or a negation is not stored. `learn` accepts a sentence; with no sentence it still demonstrates `coal appears black by sunset`.
