# Maslow v0.10.251 — Intermediate progress is not a commit

**Status:** locked. Not yet run. This file is not a training-machine log. Nothing was written by this lock. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both are checked and not replaced.

## What changed

`defeat` kept a step only when that one move finished the read. Seed 211 finished `kris|eyre|is|gray` at scale 0.25. The other sentences were refused.

`accrue` separates a safe move from a commit.

| Test | Requirement |
|---|---|
| Intermediate | The protected decisions still read. The move is nonzero. The worse decoder margin improved, and neither pooling fell by more than `0.0001`. The cumulative length for that sentence is within `4.0`. |
| Commit | The protected decisions still read, and both poolings read the frozen target. |

An unchanged move does not pass. A margin that merely stays nonnegative does not pass. `4.0` is the length of the accepted moves for one sentence. It is not a multiple of the loss magnitude `0.01`.

The loss direction starts at `0.01`. Scales are `1`, `0.5`, `0.25`, and `0.125`. At most 8 iterations. The gradient and the decoder margins are recomputed after every accepted move. Only the role row of that sentence moves. The target is frozen first.

Intermediate moves stay in the temporary model. If the closure gate fails, the original weights are restored. The gate is not relaxed.

- No previously correct reading may break.
- At least one shared new both-hit, outside the evidence and the anchors.
- The carried phase 1 reading stays.
- A contradiction does not replace a stored tuple.
- The untrained copy applies the same loop. A kept update and a complete tuple are separate. It must not reproduce a shared gain.
- A passing transaction is written and reloaded.
- PEAK stays seated.

A solver failure, a missed acquisition, a broken decision, and a missed transfer are printed as different results. The file, if the gate passes, is `maslow_v01251_unseated`. The copy is not installed.

```text
maslow.exe accrue
```
