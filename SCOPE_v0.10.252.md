# Maslow v0.10.252 — Two evidence commits, five solver limits

**Status:** ran on the training machine. This file is that log. Nothing was written. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both hashes held after the diagnostic restore.

The phase 1 copies were the start. Seed 211 digest `ef57c5e6dc177be9e8da73c58d5f97ee63b1e89b35d8ba29cfc823ebff6f11b9`. Seed 223 digest `97238b886df45b129175f162fdff59b5c5606d19aa2fef8d806fab2ffadb421b`.

The banner printed `=== ACCRUE v0.10.252 ===`. The command was `raise`. The later lines say `raise`. That title was the old word left in uppercase.

Preservation was the only hard constraint. The origin of each try was the weakest-margin direction at the full room left under the budget of 4. Scale `1.000` means that origin, not the length that came back. The projection shortened every trained step that it returned.

## What both seeds committed

These two sentences are evidence. They are not transfer credit.

| Sentence | Seed 211 | Seed 223 |
|---|---|---|
| `at eyre kris is gray` | 3 steps. Lengths `0.4993`, `0.4896`, `0.4582`. Cumulative `1.4470`. Margin `-0.9527` to `0.0828`. Both poolings `kris\|eyre\|is\|gray`. | 1 step. Length `1.5353`. Margin `-0.4295` to `0.2493`. Both poolings `kris\|eyre\|is\|gray`. |
| `at balder the sky is dark` | 1 step. Length `0.9111`. Margin `-0.8396` to `0.1178`. Both poolings `sky\|balder\|is\|dark`. | 1 step. Length `1.2968`. Margin `-0.4637` to `0.2787`. Both poolings `sky\|balder\|is\|dark`. |

On seed 211 the first two kris steps still read `kris||is|gray`. The third step is the one that placed `eyre`.

## What the solver refused

Solver limitations 5 on each seed. No admissible move 0. Preservation failures 0. The margin did not move on these five. A refused projection is not a decoder rejection. There was no step to reject.

| Evidence | 211 margin and read | 223 margin and read |
|---|---|---|
| `at aits grass is not dark` | `-0.9877` `grass\|aits\|is not\|grass` | `-0.9802` `grass\|aits\|is not\|grass` |
| `at gorsebank leek is dark` | `-0.2407` `leek\|gorsebank\|is\|leek` | `-0.8754` `leek\|gorsebank\|is\|gorsebank` |
| `at minn the bole is not orange` | `-0.8820` `bole\|\|is not\|orange` | `-1.0000` `bole\|at\|is not\|orange` |
| `at hope the dart is not orange` | `-0.8515` `dart\|\|is not\|orange` | `-0.8394` `dart\|dart\|is not\|orange` |
| `at syke the grue is not black` | `-0.2815` `grue\|syke\|is not\|grue` at the attempt | `-0.8342` `grue\|syke\|is not\|grue` |

After seed 211 committed sky, the later read of grue was mean `is|syke|is not|grue` and sum `grue|syke|is not|grue`. Grue was not a protected row. The suite did not count it as a break.

Seed 211: solver limitations 5. No admissible move 0. Preservation failures 0. Acquisition short 5. Committed 2. Intermediate steps 4.

Seed 223: solver limitations 5. No admissible move 0. Preservation failures 0. Acquisition short 5. Committed 2. Intermediate steps 2.

The suite broke 0 and gained 0 on both seeds. Transfer unsuccessful. There is no shared gain outside the evidence and the anchors. The two shared commits are the evidence itself.

The probes were not trained. The stored tuples were not replaced.

## Untrained control

Solver limitations 0. No admissible move 7. Preservation failures 0. Acquisition short 7. Committed 0. Intermediate steps 7. The comparison is established. There was no shared gain to compare.

Each sentence took one step of length `4.0000` and then had no room left. The report calls that stop `no admissible move`. The margin rose. None of the reads was the frozen tuple under both poolings.

| Evidence | Margin | Mean | Sum |
|---|---|---|---|
| `at aits grass is not dark` | `-0.0407` to `0.2365` | `at\|is\|is\|dark` | `grass\|grass\|\|dark` |
| `at eyre kris is gray` | `-0.0010` to `0.1954` | `at\|eyre\|\|is` | `eyre\|eyre\|\|is` |
| `at gorsebank leek is dark` | `0.1239` to `0.2499` | `at\|gorsebank\|is\|dark` | `gorsebank\|gorsebank\|\|dark` |
| `at minn the bole is not orange` | `0.0496` to `0.2485` | `at\|minn\|\|not` | `orange\|minn\|\|orange` |
| `at hope the dart is not orange` | `-0.2970` to `0.2109` | `at\|hope\|is not\|the` | `orange\|hope\|\|the` |
| `at syke the grue is not black` | `0.0647` to `0.1976` | `at\|syke\|is not\|black` | `black\|syke\|\|black` |
| `at balder the sky is dark` | `-0.1225` to `0.1416` | `sky\|balder\|is\|dark` | `sky\|balder\|\|dark` |

On the last row the mean matched the frozen target and the sum did not. That is not a commit.

Written false. `maslow_v01252_unseated` was not created. The copy is not installed.
