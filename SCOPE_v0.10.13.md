# Maslow v0.10.13 — One reading, then the ledger

**Status:** locked. v0.9.4.7 remains the sole leading neural reader. No candidate is promoted. The v0.10.1 deployment targets are not achieved. This is not a 99.4% result.

**Starts after:** v0.10.12. That command reloads the ledger. This command adds one local reading when a checkpoint is already on disk. It does not train, and it does not write a substitute.

Command: `maslow.exe acquire`.

The sentence is `day sky is blue`. That wording is in the color domain. The foundation grammar does not parse it.

If `maslow_v0947_00910001_val.safetensors` (or the two older names) is present, it is loaded as the local 70,235 architecture, classified once, and dropped. The local word path runs the backbone twice: once for the sentence and once for its words. The five field names are stored unverified. `what is sky` says nothing. The file bytes are unchanged. The reading is not scored.

If no checkpoint is present, nothing is interpreted and the fresh 84,800 specialist is not loaded instead.

`oak is not hot at dawn` is written. After restart the conflict is still `hot denied`, and the checkpoint is not loaded for that answer.

A score is not a promotion.
