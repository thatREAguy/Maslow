# Maslow v0.10.264 — Kris alone, then a stop

**Status:** ran on the training machine. This file is that log. Nothing was written. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both hashes held after the restore.

The phase 1 copies were the start. Seed 211 digest `ef57c5e6dc177be9e8da73c58d5f97ee63b1e89b35d8ba29cfc823ebff6f11b9`. Seed 223 digest `97238b886df45b129175f162fdff59b5c5606d19aa2fef8d806fab2ffadb421b`.

## What was applied

Correction 1, `at aits grass is not dark`, role 4. Both seeds were a solver limitation. The margin did not move. Seed 211 stayed at `-0.9877`. Seed 223 stayed at `-0.9802`. The step was counted as kept because no prior hit moved. It did not change the weights.

Correction 2, `at eyre kris is gray`, role 3. Both seeds acquired it.

| Seed | Length | Margin | Boundaries |
|---|---|---|---|
| 211 | `0.9360` | `-0.9527` to `0.0234` | 24 to 36 |
| 223 | `0.2898` | `-0.4295` to `0.0824` | 24 |

Seed 211 then lost two prior hits, both poolings. `numbat is gray at rinn` went from `numbat|rinn|is|gray` to `numbat|numbat|is|gray`. `tapir is pale at fjeld` went from `tapir|fjeld|is|pale` to `tapir|tapir|is|pale`. Seed 223 did not lose a prior hit on this correction.

Both seeds were restored. Corrections 3 through 7 were not applied. Kept 1 of 7. That one is the grass solver limitation.

## After the restore

Broken 0. Gained 0. There is no shared suite gain. The evidence reads are the original reads. `yes kris is gray at eyre` and `yes leek is dark at gorsebank` stayed exact on both seeds. Both missed 11 corpus sentences. Shared acquired 0.

The contradiction line on `at gorsebank leek is dark` is the original read, not a new overwrite. Seed 211 still read `leek|gorsebank|is|leek`. Seed 223 still read `leek|gorsebank|is|gorsebank`. The stored tuple is `leek|gorsebank|is|dark`. The check treated that existing positive outcome as a conflict. The weights had already been restored.

## Untrained control

The control ran only the kept grass correction. Solver limitations 0. No admissible move 1. Intermediate steps 1. Committed 0. The comparison is established. There was no shared gain to compare. None of the 21 corpus sentences was exact.

Written false. `maslow_v01264_unseated` was not created. The copy is not installed.
