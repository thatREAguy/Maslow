# Maslow v0.10.265 — One context step

**Status:** ran on the training machine. This file is that log. Nothing was written. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both hashes held.

The phase 1 copies were the start. Seed 211 digest `ef57c5e6dc177be9e8da73c58d5f97ee63b1e89b35d8ba29cfc823ebff6f11b9`. Seed 223 digest `97238b886df45b129175f162fdff59b5c5606d19aa2fef8d806fab2ffadb421b`.

## What did not move

`at aits grass is not dark`, role 4. Both seeds were a solver limitation. Seed 211 stayed at `-0.9877`. Seed 223 stayed at `-0.9802`. The weights did not move. The line is `not applied. this is not a kept step.`

The context corrections were one step: `at eyre kris is gray`, `at minn the bole is not orange`, and `at hope the dart is not orange`. Each place had to beat its entity and the empty slot. Only the context row could move. The opposing part removed was `-0.2531` on seed 211 and `-0.5919` on seed 223. Both seeds were a solver limitation. Every margin stayed where it started.

| Sentence | Seed 211 | Seed 223 |
|---|---|---|
| `at eyre kris is gray` | `-0.9527` | `-0.4295` |
| `at minn the bole is not orange` | `-0.8046` | `-0.9885` |
| `at hope the dart is not orange` | `-0.7112` | `-0.6881` |

The reads stayed `kris||is|gray`, `bole||is not|orange`, and `dart||is not|orange` on seed 211. Seed 223 stayed `kris||is|gray`, `bole|at|is not|orange`, and `dart|dart|is not|orange`. The line is `joint context not applied. this is not a kept step.` `context kept false.` Kris did not run alone, so `numbat` and `tapir` did not break.

## What was counted as kept

The contract is that both seeds take a correction or neither does. The code kept a step when either digest changed, then printed both seeds as kept.

| Correction | Seed 211 | Seed 223 |
|---|---|---|
| `at gorsebank leek is dark`, role 4 | Committed. Length `0.1507`. Margin `-0.2407` to `0.1002`. Read `leek\|gorsebank\|is\|dark`. | Solver limitation. Margin stayed `-0.8754`. Read stayed `leek\|gorsebank\|is\|gorsebank`. |
| `at syke the grue is not black`, role 4 | Committed. Length `0.2497`. Margin `-0.2996` to `0.0235`. Read `grue\|syke\|is not\|black`. | Solver limitation. Margin stayed `-0.8342`. Read stayed `grue\|syke\|is not\|grue`. |
| `at balder the sky is dark`, role 1 | Solver limitation. Margin stayed `-0.8396`. Read stayed `the\|balder\|is\|dark`. | Committed. Length `0.3726`. Margin `-0.4637` to `0.0203`. Read `sky\|balder\|is\|dark`. |

`other kept 3` counts those three one-sided steps. No prior hit moved, so nothing was restored. The scored weights are not one shared correction set. Seed 211 holds leek and grue. Seed 223 holds sky.

## After the scored weights

Broken 0. Gained 0 on both seeds. There is no shared suite gain. No contradiction line was printed. The original leek read was not called a new conflict.

Both missed 11 corpus sentences. Shared acquired 0. A corpus sentence is not a suite gain.

## Untrained control

The control replayed the three counted steps and not the joint context step. Solver limitations 0. No admissible move 3. Preservation failures 0. Acquisition short 3. Committed 0. Intermediate steps 4. The comparison is established. There was no shared gain to compare. None of the 21 corpus sentences was exact. `control matched false.`

Written false. `maslow_v01265_unseated` was not created. The copy is not installed.
