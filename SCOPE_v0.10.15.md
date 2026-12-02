# Maslow v0.10.15 — A second source, then a checkpoint-free recall

**Status:** locked. v0.9.4.7 remains the sole leading neural reader. No candidate is promoted. The v0.10.1 deployment targets are not achieved. This is not a 99.4% result.

**Starts after:** v0.10.14. That command counted a second sentence as support and kept a mapped reading unverified. This command counts sources, refuses an unmapped reading, and can say a mapped fact only after a different source confirms it.

Commands: `maslow.exe acquire`, then `maslow.exe acquire-reload`.

`oak is open at dawn` and `oak  is open at dawn` are one claim from one source. The extra spaces do not verify it. A witness source does. `what is oak at dawn` says `oak is open at dawn` and still reports `hot denied`.

A local reading is stored only when every field maps. It is stored as unverified, with source `neural`. The same source cannot confirm it. Source `witness` can. The next process, with the checkpoint absent, says that fact and does not run the model.

An unmapped reading is refused. It is not written.

A score is not a promotion.
