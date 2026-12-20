# Maslow v0.10.246 — The other wording

**Status:** ran on the training machine. This file is that log. Nothing was written. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both hashes held after the diagnostic restore. The phase 1 copies were not the write.

## What the search found

The wording pool was 3781 sentences. `civet|butte|is|gray` was already read both ways, so it was not a miss. `the saiga is dark at ridge` was a miss on seed 211 only. Seed 223 already read `saiga|ridge|is|dark`. That pair was not admitted.

Seven other word orders were missed by both seeds, on both poolings, in one field:

| Anchor, already shared | Other wording | Shared reading | Row |
|---|---|---|---|
| `grass is not dark at aits` | `at aits grass is not dark` | `grass\|aits\|is not\|dark` | 4 outcome |
| `kris is gray at eyre` | `at eyre kris is gray` | `kris\|eyre\|is\|gray` | 3 context |
| `leek is dark at gorsebank` | `at gorsebank leek is dark` | `leek\|gorsebank\|is\|dark` | 4 outcome |
| `the bole is not orange at minn` | `at minn the bole is not orange` | `bole\|minn\|is not\|orange` | 3 context |
| `the dart is not orange at hope` | `at hope the dart is not orange` | `dart\|hope\|is not\|orange` | 3 context |
| `the grue is not black at syke` | `at syke the grue is not black` | `grue\|syke\|is not\|black` | 4 outcome |
| `the sky is dark at balder` | `at balder the sky is dark` | `sky\|balder\|is\|dark` | 1 entity |

The step used the first pair. That order is the anchor, then the gap. It is not the suite gold and it is not a sentence that had just gained. The other six were not updated.

## What the step did

Only row 4 of `role_q` was written. That row is the outcome query. Seed 211 loss 15.953262. Seed 223 loss 4.502367. Applied true on both.

`at aits grass is not dark` moved to `grass|aits|is not|dark` on both seeds and both poolings. The operation word stayed `is not`. The anchor `grass is not dark at aits` was not reported as moved. No retained row was reported as moved.

Seed 211 broke the carried reading. `bintur is dark at fjeld` went from `bintur|fjeld|is|dark` to `bintur|fjeld|is|fjeld` on both poolings. The outcome slot took the place name. Seed 223 did not break that sentence.

The probe `grass is dark at aits` is not a loss row. Seed 211 read `grass|aits|is|dark`. Seed 223 read `grass|aits|is|aits`. The stored tuple was not replaced. Neither seed was reported as taking the contradiction onto the evidence sentence.

Broken 1 on seed 211. Broken 0 on seed 223. Gained 0 on both. Shared gained 0. The untrained copy applied the same row. There was no shared gain to compare. Written false.

The six pairs that were not used are not a result. This run does not say that a context row would have held `bintur`.

## What did not change

The closure gate refused the write. A file is written only for a shared new both-hit, with the carried, anchor, and retained rows held. `maslow_v01246_unseated` was not kept. The copy is not installed.
