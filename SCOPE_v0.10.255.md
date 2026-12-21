# Maslow v0.10.255 — Four midpoints under the shortest coarse step

**Status:** locked. Not yet run. This file is not a training-machine log. Nothing was written by this lock. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both are checked and not replaced.

## What this changes

`least` kept the shortest of four scales. On seed 211 that was scale `0.250`, length `0.5320`, and the suite still broke 3. On seed 223 kris was scale `0.125`, length `0.2770`, and the suite broke 1. The next smaller coarse scale was not exact. The gap between those two scales was not searched.

`refine` keeps the same preservation set and the same four scales. The shortest coarse scale that reads the frozen target under both poolings is the top of a bracket. The next smaller coarse scale is the bottom. That bottom is zero when scale `0.125` already reads the target. Four midpoints are scored inside the bracket. A midpoint is kept only when both poolings read the frozen target, the protected rows still read, and the step is shorter than the one already verified. A miss moves the bottom up. It does not prove that every smaller step misses. The decoder is not treated as monotonic. This is not a claim of the global minimum.

The suite is scored after the transaction. It does not choose the step. Gold is not an argument. If no coarse scale reads the target, the largest admissible improvement is kept and there is no bracket. The closure gate is unchanged.

The file, if the gate passes, is `maslow_v01255_unseated`. The copy is not installed.

```text
maslow.exe refine
```
