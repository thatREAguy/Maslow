# Maslow v0.10.256 — The steered direction moved different rows

**Status:** ran on the training machine. This file is that log. Nothing was written. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both hashes held after the diagnostic restore.

The phase 1 copies were the start. Seed 211 digest `ef57c5e6dc177be9e8da73c58d5f97ee63b1e89b35d8ba29cfc823ebff6f11b9`. Seed 223 digest `97238b886df45b129175f162fdff59b5c5606d19aa2fef8d806fab2ffadb421b`.

Preservation candidates 24. Evaluation sentences 70. Decision boundaries 24 on each seed. The suite was not in the direction. Gold was not an argument of the step. The direction lines printed `steer steer` because the command name was already the tag.

A role 4 update used 48 retention gaps across those 24 rows. A role 3 update used 80. A role 1 update used 48. After a commit the count rose, because the acquired row was added. On the untrained copy the count was zero, and the evidence direction was kept.

## Seed 211

Solver limitations 6. No admissible move 0. Preservation failures 0. Acquisition short 6. Committed 1. Intermediate steps 2.

`at eyre kris is gray` took one step, scale `0.125`, length `0.4061`. Margin `-0.9527` to `-0.4534`. Both poolings stayed `kris||is|gray`. No scale read `kris|eyre|is|gray`. The next iteration did not move. `refine` had committed this row at length `0.3491`.

`at balder the sky is dark` committed. Scale `1` was refused: `the bole is not orange at minn` became `is|minn|is not|orange` on both poolings. Scale `0.500` was refused: the mean of `the dart is not orange at hope` became `is|hope|is not|orange`. Scale `0.250` was also exact, length `0.9437`, and was not used. The kept step is scale `0.125`, length `0.4719`. Margin `-0.8396` to `0.2491`. Both poolings `sky|balder|is|dark`. `refine` did not move this row.

Grass, leek, bole, dart, and grue did not move on their own attempts. At the grue attempt the read was `grue|syke|is not|grue`. After the sky step the later read was `is|syke|is not|grue` on both poolings.

The suite broke 1 and gained 0. `numbat` did not move.

| Sentence | Before | After |
|---|---|---|
| `yew is dark at dusk` | `yew\|dusk\|is\|dark` both | `dark\|dusk\|is\|dark` both |

The entity slot became the outcome word. Two rows changed weights, so the log does not assign this break to one of them. The broken field is the entity, which is the role sky updated.

## Seed 223

Solver limitations 4. No admissible move 0. Preservation failures 0. Acquisition short 4. Committed 3. Intermediate steps 3.

| Sentence | Kept step | Larger exact left unused | Margin | Read |
|---|---|---|---|---|
| `at aits grass is not dark` | scale `0.500`, length `1.1202` | scale `1`, length `2.2403` | `-0.9802` to `0.1396` | `grass\|aits\|is not\|dark` |
| `at eyre kris is gray` | scale `0.125`, length `0.2847` | scale `1`, length `2.2776` | `-0.4295` to `0.0364` | `kris\|eyre\|is\|gray` |
| `at balder the sky is dark` | scale `0.250`, length `0.7854` | scale `0.500`, length `1.5707` | `-0.4637` to `0.1337` | `sky\|balder\|is\|dark` |

Grass had not been acquired on this seed. Kris was acquired. Dart was not. At the dart attempt both poolings read `dart|dart|is not|orange`, margin `-0.9119`. After the sky step the later read was `hope|dart|is not|orange` on both poolings.

Scale `1` of sky was refused. The mean of `bintur is dark at fjeld` became `dark|fjeld|is|dark`. The sum stayed `bintur|fjeld|is|dark`.

Leek, bole, and grue did not move. Leek stayed `leek|gorsebank|is|gorsebank` at `-0.9349`. Bole stayed `bole|at|is not|orange` at `-0.9986`. Grue stayed `grue|syke|is not|grue` at `-0.7224`.

The suite broke 0 and gained 2.

| Sentence | Read |
|---|---|
| `civet is not green` | `civet\|\|is not\|green` both |
| `civet is not green at kavir` | `civet\|kavir\|is not\|green` both |

Neither is on seed 211. `quagga` did not recur. Three rows changed weights, so the log does not assign the gains to one step.

## Transfer

Unsuccessful. Seed 211 gained 0. Seed 223 gained the two civet sentences. There is no shared gain outside the evidence and the anchors.

| | `refine` | `steer` |
|---|---|---|
| 211 kris | committed, length `0.3491` | not acquired. margin `-0.4534`. read `kris\|\|is\|gray` |
| 211 sky | not moved | committed, length `0.4719` |
| 223 grass | not moved | committed, length `1.1202` |
| 223 kris | length `0.2251` | length `0.2847` |
| 223 dart | length `0.1877` | not acquired |
| 223 sky | length `0.2843` | length `0.7854` |
| 211 broken | 1, the numbat sum | 1, `yew` entity both |
| 223 broken | 0 | 0 |
| 223 gained | `quagga` | two civet rows |

The probes were not trained. The stored tuples were not replaced.

## Untrained control

No retention rows, so the evidence direction was kept. Solver limitations 0. No admissible move 7. Preservation failures 0. Acquisition short 7. Committed 0. Intermediate steps 7. The comparison is established. There was no shared gain to compare. Sky did not move. None of the seven read the frozen target under both poolings.

| Evidence | Steps | Margin | Mean | Sum |
|---|---|---|---|---|
| `at aits grass is not dark` | 1, length `4` | `-0.0346` to `0.2053` | `dark\|aits\|\|dark` | `grass\|grass\|\|dark` |
| `at eyre kris is gray` | 1, length `4` | `-0.0011` to `0.0236` | `kris\|eyre\|\|gray` | `kris\|eyre\|\|gray` |
| `at gorsebank leek is dark` | 1, length `4` | `0.0720` to `0.2476` | `is\|leek\|\|dark` | `gorsebank\|gorsebank\|\|dark` |
| `at minn the bole is not orange` | 2, lengths `2` and `2` | `-0.2116` to `0.2013` | `is\|minn\|\|orange` | `orange\|minn\|\|orange` |
| `at hope the dart is not orange` | 1, length `4` | `-0.1458` to `0.1722` | `is\|hope\|is\|not` | `orange\|hope\|\|orange` |
| `at syke the grue is not black` | 1, length `4` | `-0.1172` to `0.0735` | `is\|syke\|is not\|black` | `black\|syke\|\|black` |
| `at balder the sky is dark` | 0 | `-0.1098` | `is\|balder\|\|dark` | `balder\|balder\|\|dark` |

Written false. `maslow_v01256_unseated` was not created. The copy is not installed.
