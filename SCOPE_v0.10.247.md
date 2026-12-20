# Maslow v0.10.247 — One grouped step

**Status:** locked. Not yet run. This file is not a training-machine log. Nothing was written by this lock. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both are checked and not replaced.

## What v0.10.246 showed

`other` found seven word orders that both seeds miss in one field. It updated only the first, an outcome row. Both seeds learned that one wording. Seed 211's carried outcome became the place name. Shared gained 0. Nothing was written. The other six were not updated. Choosing the first pair is not a reason to prefer it.

## What changed

The admission rule is the same. Every pair that passes is this step, not the first one. The seven targets from the last search are not hardcoded. They are frozen, as strings, before either seed is changed.

The pairs are grouped by the missed row. Each row is its own mean of `loss_sign`. The mean is applied on its own, from the frozen weights, and kept only when the carried reading and every anchor still read the stored tuple. The kept rows are then written once, at magnitude 0.01. A row that fails the check is not in that write.

The operation row is not written. The backbone, the embeddings, the position table, the polarity head, and the none vector are not written. The evidence sentences and the anchors are not transfer credit.

There is no guarantee of a shared gain. The closure gate is the same. A file is written only for a shared new both-hit, with carried, anchor, and retained rows held, no contradiction overwrite, and the untrained copy not matching that both-hit. The diagnostic call restores the phase 1 copies. The write path, if it is reached, is `maslow_v01247_unseated`. The copy is not installed.

```text
maslow.exe group
```
