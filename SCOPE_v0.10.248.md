# Maslow v0.10.248 — Each sentence, one row

**Status:** locked. Not yet run. This file is not a training-machine log. Nothing was written by this lock. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both are checked and not replaced.

## What v0.10.247 showed

`group` averaged the sentences that share a row and wrote the rows together. Seed 211 left out the outcome row because the carried outcome became `bintur`. Seed 223 kept all three rows. One frozen target matched on seed 211. Three matched on seed 223. The suite broke 10 and 3. Shared gained 0. Nothing was written.

Averaging those seven gradients is not the next step.

## What changed

Each admitted sentence is its own `loss_sign`. Only that sentence's role row of `role_q` may move. The backbone is held fixed while the margin is taken, so the constraint gradient is the row, not the rest of the reader. The operation row is not written. The embeddings, the position table, the polarity head, and the none vector are not written.

A margin of that row is a constraint only when it already holds. The projection has to be feasible. After the step, every frozen decision that both poolings already agreed on has to read the same tuple, and the evidence has to read its frozen target. If either fails, that sentence is not applied. The next sentence starts from the weights that were actually kept. The seven slopes are not added together and they are not averaged.

The targets are frozen before either seed is changed. Gold does not choose them. A suite gain does not choose them. Evidence sentences and anchors are not transfer credit.

Attempted and applied are different reports. If the untrained copy applies nothing, the comparison is not established. That is not `step taken true`.

The closure gate is otherwise the same. The diagnostic call restores the phase 1 copies. The write path, if it is reached, is `maslow_v01248_unseated`. The copy is not installed.

```text
maslow.exe each
```
