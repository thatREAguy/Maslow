# Maslow v0.10.251 — Intermediate progress is not a commit

**Status:** ran on the training machine. This file is that log. Nothing was written. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both hashes held after the diagnostic restore.

The phase 1 copies were the start. Seed 211 digest `ef57c5e6dc177be9e8da73c58d5f97ee63b1e89b35d8ba29cfc823ebff6f11b9`. Seed 223 digest `97238b886df45b129175f162fdff59b5c5606d19aa2fef8d806fab2ffadb421b`.

The same seven frozen targets. A solver failure is a projection that was not feasible. It is not, by itself, a broken decision. A missed acquisition is a sentence that did not read the frozen target. A missed transfer is no shared gain outside the evidence and the anchors.

## Seed 211

Solver failures 6. Preservation failures 0. Acquisition short 6. Committed 1. Intermediate steps 1.

`at eyre kris is gray` committed. Scale 0.500 was not kept: `quoll is not blue at jebel` read `quoll|jebel|is not|blue` on both poolings, and that was not its protected tuple. Scale 0.250 was kept. Margin `-0.9527` to `0.1365`. Cumulative length `1.7351`. Both poolings read `kris|eyre|is|gray`.

The other six sentences were projection-infeasible. Their margins did not move.

| Evidence | Margin | Read |
|---|---|---|
| `at aits grass is not dark` | `-0.9877` | `grass\|aits\|is not\|grass` |
| `at gorsebank leek is dark` | `-0.2407` | `leek\|gorsebank\|is\|leek` |
| `at minn the bole is not orange` | `-0.8270` | `bole\|\|is not\|orange` |
| `at hope the dart is not orange` | `-0.8528` | `dart\|\|is not\|orange` |
| `at syke the grue is not black` | `-0.2815` | `grue\|syke\|is not\|grue` |
| `at balder the sky is dark` | `-0.8396` | `the\|balder\|is\|dark` |

The suite broke 0 and gained 0.

## Seed 223

Solver failures 7. Preservation failures 0. Acquisition short 7. Committed 0. Intermediate steps 2.

`at eyre kris is gray` took two intermediate steps, then the next projection was infeasible. Those two counts are the same sentence, not two extra sentences.

| Step | Margin | Cumulative | Mean | Sum |
|---|---|---|---|---|
| start | `-0.4295` | `0` | `kris\|\|is\|gray` | `kris\|\|is\|gray` |
| 1, scale 1 | `-0.0320` | `0.2886` | `kris\|\|is\|gray` | `kris\|\|is\|gray` |
| 2, scale 1 | `-0.0003` | `0.3208` | `kris\|\|is\|gray` | `kris\|eyre\|is\|gray` |

The sum read the frozen target. The mean did not. That is not a commit. The other six sentences were projection-infeasible and their margins did not move. The suite broke 0 and gained 0.

Transfer unsuccessful. There is no shared gain outside the evidence and the anchors.

## Untrained control

Solver failures 0. Preservation failures 0. Acquisition short 7. Committed 0. Intermediate steps 56. The comparison is established. There was no shared gain to compare.

Each sentence used all 8 iterations. The worse margin rose. None of the reads was the frozen tuple. The loop stopped because the iteration budget ended.

| Evidence | Margin | Cumulative | Mean | Sum |
|---|---|---|---|---|
| `at aits grass is not dark` | `-0.0349` to `0.0050` | `0.2093` | `aits\|is\|\|dark` | `grass\|grass\|\|dark` |
| `at eyre kris is gray` | `-0.0023` to `0.0075` | `0.1617` | `eyre\|eyre\|\|gray` | `eyre\|eyre\|\|gray` |
| `at gorsebank leek is dark` | `-0.1954` to `0.0126` | `0.7445` | `at\|gorsebank\|\|dark` | `gorsebank\|gorsebank\|\|dark` |
| `at minn the bole is not orange` | `-0.0372` to `0.0127` | `0.2804` | `the\|minn\|\|orange` | `orange\|minn\|\|orange` |
| `at hope the dart is not orange` | `0.0028` to `0.0073` | `0.1553` | `is\|hope\|\|orange` | `orange\|hope\|\|orange` |
| `at syke the grue is not black` | `0.0050` to `0.0071` | `0.0579` | `is\|syke\|\|black` | `black\|syke\|\|black` |
| `at balder the sky is dark` | `-0.1242` to `0.0286` | `0.6709` | `sky\|balder\|\|is` | `sky\|balder\|\|dark` |

Written false. `maslow_v01251_unseated` was not created. The copy is not installed.
