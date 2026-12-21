# Maslow v0.10.252 — Preservation is hard. Acquisition is the step.

**Status:** locked. Not yet run. This file is not a training-machine log. Nothing was written by this lock. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both are checked and not replaced.

## What changed

`accrue` put the acquisition gaps and the held decisions in one projection. Thirteen of fourteen trained attempts came back as a solver failure, and the margin did not move.

`raise` does not ask that projection to finish the read. Preservation is the only hard constraint. The step follows the weakest corrective margin. Its length is at most the room left under the budget of `4`, then one half, one quarter, and one eighth of that room. The loss magnitude `0.01` is not the step.

| | Intermediate | Commit |
|---|---|---|
| Protected decisions still read | Required | Required |
| The worse decoder margin improved | Required | Required |
| Both poolings read the frozen target | Not required | Required |
| The move fits the budget | Required | Required |
| A shared gain outside the evidence | Scored after | Required to close |

A solver limitation means the projection did not return a finite feasible step. No admissible move means a step was available and the decoder margin did not improve. Those are not the same result, and neither one is a broken decision. The closure gate is not relaxed. The file, if the gate passes, is `maslow_v01252_unseated`. The copy is not installed.

```text
maslow.exe raise
```
