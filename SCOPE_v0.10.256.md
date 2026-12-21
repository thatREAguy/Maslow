# Maslow v0.10.256 — The direction uses the retention rows

**Status:** locked. Not yet run. This file is not a training-machine log. Nothing was written by this lock. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both are checked and not replaced.

## What this changes

`refine` shortened the kris step to length `0.3491` on seed 211 and `0.2251` on seed 223. Seed 211 still broke one sum: `numbat is gray at rinn` stayed `numbat|rinn|is|gray` on the mean and became `numbat|numbat|is|gray` on the sum. That is a context collision. Another shorter step is not this command.

`steer` keeps the four scales and does not add midpoints. Before those scales are scored, the direction is changed. The evidence term is the same weakest-gap direction as before. The retention term is the correct span minus the current competing word, under both poolings, on the carried reading, the anchors, and the retained rows. When the correct context is a word, the absence slot is a second gap and it is not pooled. The two terms are normalized and added at equal weight. That weight is not chosen from the suite. The suite is not in the direction. Gold is not an argument.

The hard constraints stay. A kept step still has to leave the protected tuples reading, and the decoded tuple is checked after it. The shortest of the four scales that reads the frozen target is kept. If none does, the largest admissible improvement is kept. The closure gate is unchanged.

The file, if the gate passes, is `maslow_v01256_unseated`. The copy is not installed.

```text
maslow.exe steer
```
