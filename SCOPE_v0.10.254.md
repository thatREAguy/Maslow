# Maslow v0.10.254 — The smallest exact step

**Status:** locked. Not yet run. This file is not a training-machine log. Nothing was written by this lock. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both are checked and not replaced.

## What this changes

`held` kept the first scale that read the frozen target. On seed 211 that step was length `2.1279`. On seed 223 it was `2.2164`. `raise` had used `1.4470` and `1.5353` for the same sentence. The longer steps also moved dart onto `dart|hope|is not|orange` on both seeds, and bole onto `bole|minn|is not|orange` on seed 211. Those sentences were already evidence. They are not independent transfer. The same steps broke 7 correct rows on seed 211 and 5 on seed 223.

`least` keeps that preservation set. The suite is still scored and is still not a constraint. Gold is still not an argument of the step. The four scales are all scored. The step that is kept is the shortest one that reads the frozen target under both poolings and still reads the protected rows. A longer exact step is not used. If none of the four reads the target, the largest admissible improvement is kept, as before. A newly acquired reading is protected after that commit. The closure transaction is unchanged.

The file, if the gate passes, is `maslow_v01254_unseated`. The copy is not installed.

```text
maslow.exe least
```
