# Maslow v0.10.255 — The shorter step left one sum

**Status:** ran on the training machine. This file is that log. Nothing was written. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both hashes held after the diagnostic restore.

The phase 1 copies were the start. Seed 211 digest `ef57c5e6dc177be9e8da73c58d5f97ee63b1e89b35d8ba29cfc823ebff6f11b9`. Seed 223 digest `97238b886df45b129175f162fdff59b5c5606d19aa2fef8d806fab2ffadb421b`.

Preservation candidates 24. Evaluation sentences 70. Decision boundaries 24 on each seed. The suite was not a constraint. Gold was not an argument of the step. The midpoint lines printed `refine refine` because the command name was already the tag.

## Seed 211

Solver limitations 6. No admissible move 0. Preservation failures 0. Acquisition short 6. Committed 1. Intermediate steps 1.

`at eyre kris is gray` was bracketed `0.1250 .. 0.2500`.

| Scale | Result | Length | Margin | Read |
|---|---|---|---|---|
| `0.1875` | exact | `0.3990` | `0.1080` | `kris\|eyre\|is\|gray` |
| `0.1562` | miss | | | `kris\|\|is\|gray` |
| `0.1719` | exact | `0.3657` | `0.0437` | `kris\|eyre\|is\|gray` |
| `0.1641` | exact | `0.3491` | `0.0031` | `kris\|eyre\|is\|gray` |

The kept step is scale `0.164`, length `0.3491`. Margin `-0.9527` to `0.0031`. Both poolings read `kris|eyre|is|gray`. The scale `1` step, length `2.1279`, was also exact and was not used. `least` had kept length `0.5320`. This was the only weight change.

Bole and dart were not already read after it. On `least` they were. Bole stayed `bole||is not|orange` at margin `-0.3804`. Dart's mean was `dart||is not|orange` and its sum was `dart|hope|is not|orange`, margin `-0.1581`. Grass, leek, grue, and sky did not move. Sky stayed `the|balder|is|dark` at `-0.8396`.

The suite broke 1 and gained 0. `least` had broken 3 and gained `tahr`.

| Sentence | Before | After |
|---|---|---|
| `numbat is gray at rinn` | `numbat\|rinn\|is\|gray` both | mean stayed. sum `numbat\|numbat\|is\|gray` |

The mean held. The sum put the entity in the context slot. That is a broken both-hit. `coypu`, `tapir`, and `tahr` did not move.

## Seed 223

Solver limitations 4. No admissible move 0. Preservation failures 0. Acquisition short 4. Committed 3. Intermediate steps 3.

`at eyre kris is gray` was bracketed `0.0000 .. 0.1250`. Scales `0.0625` and `0.0938` missed, both reading `kris||is|gray`. Scale `0.1094` was exact, length `0.2424`, margin `0.0274`. Scale `0.1016` was exact, length `0.2251`, margin `0.0040`. The kept step is scale `0.102`, length `0.2251`. Margin `-0.4295` to `0.0040`. Both poolings `kris|eyre|is|gray`. `least` had kept length `0.2770`.

`at hope the dart is not orange` was not already read. Its own bracket was `0.0000 .. 0.1250`.

| Scale | Result | Length | Margin | Read |
|---|---|---|---|---|
| `0.0625` | miss | | | `dart\|dart\|is not\|orange` |
| `0.0938` | exact | `0.2048` | `0.0273` | `dart\|hope\|is not\|orange` |
| `0.0781` | miss | | | `dart\|dart\|is not\|orange` |
| `0.0859` | exact | `0.1877` | `0.0101` | `dart\|hope\|is not\|orange` |

The kept step is scale `0.086`, length `0.1877`. Margin `-0.6699` to `0.0101`. Scale `0.0781` missed between two exact scales. The search did not look below that miss. Scale `0.250` was also exact, length `0.5460`, and was not used.

`at balder the sky is dark` was bracketed `0.1250 .. 0.2500`. Scales `0.1875` and `0.1562` were exact, lengths `0.3412` and `0.2843`. Scales `0.1406` and `0.1484` missed, both reading `the|balder|is|dark`. The kept step is scale `0.156`, length `0.2843`. Margin `-0.4637` to `0.0077`. Both poolings `sky|balder|is|dark`. The scale `1` step, length `1.8195`, was not used. `least` had kept length `0.4549`.

Grass, leek, bole, and grue did not move. Bole stayed `bole|at|is not|orange` at `-0.9964`.

The suite broke 0 and gained 1. `least` had broken 1 and gained 1. The `opal` break did not recur. The gain is the same `quagga is not blue at karst`, both poolings `quagga|karst|is not|blue`. It is not on seed 211. Three rows changed weights, so the log does not say which step gained it.

## Transfer

Unsuccessful. Seed 211 gained 0. Seed 223 gained `quagga`. There is no shared gain outside the evidence and the anchors. The commits are evidence.

| Step | `held` | `least` | `refine` |
|---|---|---|---|
| 211 kris | `2.1279` | `0.5320` | `0.3491` |
| 223 kris | `2.2164` | `0.2770` | `0.2251` |
| 223 dart | no step of its own | `0.2744` | `0.1877` |
| 223 sky | `1.8195` | `0.4549` | `0.2843` |
| 211 broken | 7 | 3 | 1 |
| 223 broken | 5 | 1 | 0 |

The final margins on the kept reads are `0.0031`, `0.0040`, `0.0101`, and `0.0077`. Each one is exact under both poolings.

The probes were not trained. The stored tuples were not replaced.

## Untrained control

Solver limitations 0. No admissible move 7. Preservation failures 0. Acquisition short 7. Committed 0. Intermediate steps 6. The comparison is established. There was no shared gain to compare. Kris did not move. The other six used the budget of `4` and did not read the frozen target under both poolings.

| Evidence | Steps | Margin | Mean | Sum |
|---|---|---|---|---|
| `at aits grass is not dark` | 1, length `4` | `-0.0349` to `0.1974` | `is\|is\|\|dark` | `grass\|grass\|\|dark` |
| `at eyre kris is gray` | 0 | `-0.0013` | `is\|at\|\|kris` | `kris\|eyre\|\|kris` |
| `at gorsebank leek is dark` | 1, length `4` | `0.0020` to `0.1745` | `dark\|at\|\|dark` | `gorsebank\|gorsebank\|\|dark` |
| `at minn the bole is not orange` | 1, length `4` | `-0.0607` to `0.0872` | `orange\|minn\|\|bole` | `orange\|minn\|\|bole` |
| `at hope the dart is not orange` | 1, length `4` | `-0.0079` to `0.2006` | `orange\|hope\|\|orange` | `orange\|hope\|\|orange` |
| `at syke the grue is not black` | 1, length `4` | `-0.3241` to `0.0971` | `black\|syke\|\|black` | `black\|syke\|\|black` |
| `at balder the sky is dark` | 1, length `4` | `-0.1060` to `-0.0155` | `sky\|balder\|\|dark` | `dark\|balder\|\|dark` |

Written false. `maslow_v01255_unseated` was not created. The copy is not installed.
