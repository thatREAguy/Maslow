# Maslow v0.10.253 — The suite was scored, and it broke

**Status:** ran on the training machine. This file is that log. Nothing was written. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both hashes held after the diagnostic restore.

The phase 1 copies were the start. Seed 211 digest `ef57c5e6dc177be9e8da73c58d5f97ee63b1e89b35d8ba29cfc823ebff6f11b9`. Seed 223 digest `97238b886df45b129175f162fdff59b5c5606d19aa2fef8d806fab2ffadb421b`.

Preservation candidates 24. Evaluation sentences 70. Decision boundaries 24 on each seed. `raise` had reported 75 and 79. The suite was not a constraint. Gold was not an argument of the step.

## Seed 211

Solver limitations 4. No admissible move 0. Preservation failures 0. Acquisition short 4. Committed 3. Intermediate steps 1.

`at eyre kris is gray` committed in one step. Length `2.1279`. Margin `-0.9527` to `0.2500`. Both poolings read `kris|eyre|is|gray`. That was the only weight change. After it, `at minn the bole is not orange` already read `bole|minn|is not|orange` and `at hope the dart is not orange` already read `dart|hope|is not|orange`. Those two are counted as commits. Neither took a step. Margin `0.2500` on both.

Grass, leek, grue, and sky were solver limitations. Their margins did not move. Sky's margin at the attempt was still `-0.8396`, and the read was `the|balder|is|dark`.

The suite broke 7 and gained 1. The gain is `tahr is gray at cay`, both poolings `tahr|cay|is|gray`. It is not shared.

| Sentence | Before | After |
|---|---|---|
| `lichen is not yellow` | `lichen\|\|is not\|yellow` | `lichen\|lichen\|is not\|yellow` |
| `numbat is gray at rinn` | `numbat\|rinn\|is\|gray` | `numbat\|numbat\|is\|gray` |
| `zebu is not white` | `zebu\|\|is not\|white` | `zebu\|zebu\|is not\|white` |
| `oryx is not dark` | `oryx\|\|is not\|dark` | `oryx\|oryx\|is not\|dark` |
| `coypu is pale` | `coypu\|\|is\|pale` | `coypu\|coypu\|is\|pale` |
| `okapi is gray` | `okapi\|\|is\|gray` | `okapi\|okapi\|is\|gray` |
| `tapir is pale at fjeld` | `tapir\|fjeld\|is\|pale` | `tapir\|tapir\|is\|pale` |

Only the kris row changed weights on this seed, so these seven losses and the one gain are from that step.

## Seed 223

Solver limitations 4. No admissible move 0. Preservation failures 0. Acquisition short 4. Committed 3. Intermediate steps 2.

| Sentence | What happened |
|---|---|
| `at eyre kris is gray` | One step, length `2.2164`. Margin `-0.4295` to `0.2500`. Both poolings `kris\|eyre\|is\|gray`. |
| `at hope the dart is not orange` | Already read `dart\|hope\|is not\|orange` after that step. Margin `0.0918`. Counted as a commit. No step. |
| `at balder the sky is dark` | One step, length `1.8195`. Margin `-0.4637` to `0.3312`. Both poolings `sky\|balder\|is\|dark`. |

Grass, leek, bole, and grue were solver limitations. Their margins did not move. Bole stayed `bole|at|is not|orange` at margin `-1.0000`.

The suite broke 5 and gained 0.

| Sentence | Before | After |
|---|---|---|
| `quokka is not white` | `quokka\|\|is not\|white` | `quokka\|quokka\|is not\|white` |
| `mink is pale` | `mink\|\|is\|pale` | `pale\|\|is\|pale` |
| `mink is pale at auk` | `mink\|auk\|is\|pale` | `pale\|auk\|is\|pale` |
| `okapi is gray at puna` | `okapi\|puna\|is\|gray` | `gray\|puna\|is\|gray` |
| `paca is not green` | `paca\|\|is not\|green` | `paca\|paca\|is not\|green` |

Two rows changed weights here, context and then entity. The log does not separate which step broke which sentence.

## Transfer

Unsuccessful. There is no shared gain outside the evidence and the anchors. Seed 211's `tahr` gain is not on seed 223. The commits are evidence sentences. They are not transfer credit.

`raise` broke 0 with 75 and 79 boundaries. This run broke 7 and 5 with 24. The rows that broke were correct both-hits, and they were not in the 24. Taking the whole suite out of the constraint set removed those correct reads along with any wrong agreed reads. This log does not separate the two.

The probes were not trained. The stored tuples were not replaced.

## Untrained control

Solver limitations 0. No admissible move 7. Preservation failures 0. Acquisition short 7. Committed 0. Intermediate steps 7. The comparison is established. There was no shared gain to compare.

| Evidence | Steps | Margin | Mean | Sum |
|---|---|---|---|---|
| `at aits grass is not dark` | 2, lengths `2` and `2` | `-0.0453` to `0.0893` | `dark\|\|\|dark` | `grass\|grass\|\|dark` |
| `at eyre kris is gray` | 1, length `4` | `0.0012` to `0.0360` | `gray\|eyre\|\|gray` | `gray\|eyre\|\|gray` |
| `at gorsebank leek is dark` | 1, length `4` | `-0.0195` to `0.2363` | `dark\|at\|\|dark` | `gorsebank\|gorsebank\|\|dark` |
| `at minn the bole is not orange` | 1, length `4` | `-0.4134` to `-0.0145` | `orange\|the\|\|not` | `orange\|the\|\|orange` |
| `at hope the dart is not orange` | 1, length `4` | `-0.1627` to `0.0904` | `orange\|hope\|\|orange` | `orange\|hope\|\|orange` |
| `at syke the grue is not black` | 0 | `-0.0538` | `at\|syke\|\|at` | `black\|syke\|\|not` |
| `at balder the sky is dark` | 1, length `4` | `-0.1073` to `0.1979` | `sky\|balder\|is\|dark` | `sky\|balder\|\|dark` |

Grue did not move. On sky the mean matched the frozen target and the sum did not. That is not a commit. The other stops are the budget of `4` used up before the exact read.

Written false. `maslow_v01253_unseated` was not created. The copy is not installed.
