# Maslow v0.10.249 — The control is not the full tuple

**Status:** locked. Not yet run. This file is not a training-machine log. Nothing was written by this lock. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both are checked and not replaced.

## What was wrong

`each` applied a step only when the evidence read the whole frozen tuple. The untrained copy has errors in more than one row. One row cannot repair the others, so that copy applied 0 and the comparison was not established. That was the control failing its own requirement, not a failed transfer.

## What changed

The trained gate is the same. A trained step is kept only when the projection is feasible, the existing decisions still read, and the evidence reads the frozen target.

The untrained control applies the same row update when its own projection is feasible and its own decisions still read. Whether the full tuple was acquired is a separate count. The comparison is established when that update was applied. It is the shared transfer. The untrained copy must not reproduce a shared gain. Acquiring the tuple is not that comparison.

Attempted, applied, and acquired are three reports. The diagnostic call restores the phase 1 copies. The write path, if it is reached, is `maslow_v01249_unseated`. The copy is not installed.

```text
maslow.exe trial
```
