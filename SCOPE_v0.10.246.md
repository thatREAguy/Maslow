# Maslow v0.10.246 — The other wording

**Status:** locked. Not yet run. This file is not a training-machine log. Nothing was written by this lock. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both are checked and not replaced.

## What v0.10.245 showed

`narrow` updated only row 3 of `role_q`. Seed 211's gap moved from `saiga|saiga|is|dark` to `saiga|ridge|is|dark`. Broken 0. No retained row dropped `not`. Seed 223 already read the gap and gained 0 on the suite. Shared gained 0. Nothing was written.

One seed had nothing to correct. The row mask is not the part that failed.

## What changed

The mask stays. The evidence rule changes.

A sentence is an anchor only when both seeds and both poolings already share one grounded reading. The other wording is the other order of those words: `the civet is gray at butte` and `at butte the civet is gray` are the same kind of pair. The target is the anchor reading. It is not the suite gold. It is not chosen because `tenrec`, `quokka`, or `quoll` moved.

The other wording is evidence only when both seeds miss it, on both poolings, and every one of those four reads differs from the anchor reading in the same single field. The step writes that field's row of `role_q` and nothing else. Entity is row 1. Context is row 3. Outcome is row 4. The operation word is row 0. A relation miss is allowed to select row 0. A regression is still rejected.

One pair is this step. Eligible pairs are sorted by the anchor, then the gap. The first is used. The others are printed and not used. A sentence in the 70-sentence suite is not evidence.

`the saiga is dark at ridge` cannot pass this rule. Seed 223 already reads it. Whether any other pair passes is not known until the run. No eligible pair means no step.

## What did not change

The phase 2 closer is the same. A file is written only for a shared new both-hit on both seeds and both poolings, with no regression, carried and anchor and retained rows held, no contradiction overwrite, and the untrained copy not matching that both-hit. The diagnostic call restores the phase 1 copies. The write path, if it is reached, is `maslow_v01246_unseated`. The copy is not installed. `narrow` is not rewritten.

```text
maslow.exe other
```
