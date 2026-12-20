# Maslow v0.10.250 — The target span is in the constraint

**Status:** locked. Not yet run. This file is not a training-machine log. Nothing was written by this lock. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both are checked and not replaced.

## What changed

`trial` protected margins that were already open. It did not require the frozen span to beat the others. A feasible step could leave the word unchanged, and the trained gate then restored it.

`defeat` puts both requirements in one constraint, on the one role row:

- For the sum and for the mean, the frozen span has to clear every other span by `0.001`.
- A placed context also has to clear the empty slot. The slot is not pooled.
- A decision that already reads correctly has to keep a margin of at least zero.

The loss direction at magnitude `0.01` is the start. The constraint sets the rest of the step. A second loss magnitude is not searched. If the full step misses the decoder, the same direction is read at one half, one quarter, one eighth, one sixteenth, and one thirty-second. The decoder is the check, not the linear gap.

A trained seed keeps a step only when that read is the frozen target and the existing decisions still read. The untrained control is the `trial` control: the same constrained update is applied when it is feasible and its own decisions still read. Acquiring the full tuple is a separate count. The comparison is the shared transfer, and it starts only when that update was applied.

The closure gate is not relaxed. Evidence and anchors are not transfer credit. The write and the reload run only when every closure requirement passes. The file would be `maslow_v01250_unseated`. The copy is not installed.

```text
maslow.exe defeat
```
