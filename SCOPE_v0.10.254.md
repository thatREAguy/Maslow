# Maslow v0.10.254 — The shorter step still broke rows

**Status:** ran on the training machine. This file is that log. Nothing was written. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both hashes held after the diagnostic restore.

The phase 1 copies were the start. Seed 211 digest `ef57c5e6dc177be9e8da73c58d5f97ee63b1e89b35d8ba29cfc823ebff6f11b9`. Seed 223 digest `97238b886df45b129175f162fdff59b5c5606d19aa2fef8d806fab2ffadb421b`.

Preservation candidates 24. Evaluation sentences 70. Decision boundaries 24 on each seed. The suite was not a constraint. Gold was not an argument of the step.

## Seed 211

Solver limitations 4. No admissible move 0. Preservation failures 0. Acquisition short 4. Committed 3. Intermediate steps 1.

`at eyre kris is gray` committed at scale `0.250`, length `0.5320`. The scale `1` step was also exact, length `2.1279`, and was not used. Margin `-0.9527` to `0.2191`. Both poolings read `kris|eyre|is|gray`. That was the only weight change.

After it, bole already read `bole|minn|is not|orange` at margin `0.0632`, and dart already read `dart|hope|is not|orange` at margin `0.0808`. Both are counted as commits. Neither took a step. On `held` those margins were `0.2500`.

Grass, leek, grue, and sky were solver limitations. Their margins did not move. Sky stayed `the|balder|is|dark` at `-0.8396`.

The suite broke 3 and gained 1. `held` had broken 7. The gain is the same `tahr is gray at cay`, both poolings `tahr|cay|is|gray`. It is not shared.

| Sentence | Before | After |
|---|---|---|
| `numbat is gray at rinn` | `numbat\|rinn\|is\|gray` both | `numbat\|numbat\|is\|gray` both |
| `coypu is pale` | `coypu\|\|is\|pale` both | mean stayed. sum `coypu\|coypu\|is\|pale` |
| `tapir is pale at fjeld` | `tapir\|fjeld\|is\|pale` both | `tapir\|tapir\|is\|pale` both |

Only the kris row changed weights, so these three losses and the one gain are from the length `0.5320` step. `coypu` is a break because the sum left the stored both-hit. The mean did not move.

## Seed 223

Solver limitations 4. No admissible move 0. Preservation failures 0. Acquisition short 4. Committed 3. Intermediate steps 3.

| Sentence | What happened |
|---|---|
| `at eyre kris is gray` | Scale `0.125`, length `0.2770`. The scale `1` step was also exact, length `2.2164`, and was not used. Margin `-0.4295` to `0.0689`. Both poolings `kris\|eyre\|is\|gray`. |
| `at hope the dart is not orange` | Not already read after that step. Its own step, scale `0.125`, length `0.2744`. Scale `0.250` was also exact, length `0.5488`, and was not used. Margin `-0.6555` to `0.0602`. Both poolings `dart\|hope\|is not\|orange`. |
| `at balder the sky is dark` | Scale `0.250`, length `0.4549`. The scale `1` step was also exact, length `1.8195`, and was not used. Margin `-0.4637` to `0.1089`. Both poolings `sky\|balder\|is\|dark`. |

Grass, leek, bole, and grue were solver limitations. Their margins did not move. Bole stayed `bole|at|is not|orange` at `-0.9973`.

On `held`, dart was already read after the long kris step and took no step. Here the short kris step did not do that. Dart took its own update.

The suite broke 1 and gained 1. `held` had broken 5 and gained 0.

| Sentence | Before | After |
|---|---|---|
| `during clee the opal is gray` | `opal\|clee\|is\|gray` both | mean `opal\|\|is\|gray`. sum stayed `opal\|clee\|is\|gray` |

The gain is `quagga is not blue at karst`, both poolings `quagga|karst|is not|blue`. It is not on seed 211. Three rows changed weights here, so the log does not say which step broke `opal` or gained `quagga`.

## Transfer

Unsuccessful. There is no shared gain outside the evidence and the anchors. Seed 211 gained `tahr`. Seed 223 gained `quagga`. The commits are evidence. They are not transfer credit.

The shorter exact step reduced the breaks from 7 and 5 to 3 and 1. It did not remove them. Bole and dart still arrived on seed 211 with no step of their own. They did not arrive that way on seed 223.

The probes were not trained. The stored tuples were not replaced.

## Untrained control

Solver limitations 0. No admissible move 7. Preservation failures 0. Acquisition short 7. Committed 0. Intermediate steps 7. The comparison is established. There was no shared gain to compare. None of the seven read the frozen target under both poolings. Sky did not move. The other six used the budget of `4` and stopped.

| Evidence | Steps | Margin | Mean | Sum |
|---|---|---|---|---|
| `at aits grass is not dark` | 1, length `4` | `-0.0361` to `0.2050` | `not\|\|is\|dark` | `grass\|grass\|\|dark` |
| `at eyre kris is gray` | 1, length `4` | `-0.0126` to `0.2344` | `gray\|eyre\|\|is` | `gray\|eyre\|\|gray` |
| `at gorsebank leek is dark` | 2, lengths `2` and `2` | `0.0367` to `0.2304` | `dark\|gorsebank\|\|dark` | `gorsebank\|gorsebank\|\|dark` |
| `at minn the bole is not orange` | 1, length `4` | `-0.1686` to `0.1215` | `orange\|minn\|is not\|orange` | `orange\|minn\|\|orange` |
| `at hope the dart is not orange` | 1, length `4` | `0.1732` to `0.2467` | `orange\|hope\|is\|orange` | `orange\|hope\|\|orange` |
| `at syke the grue is not black` | 1, length `4` | `-0.4090` to `0.1348` | `black\|syke\|is not\|black` | `black\|syke\|\|black` |
| `at balder the sky is dark` | 0 | `-0.1126` | `is\|balder\|\|dark` | `balder\|balder\|\|dark` |

On bole and grue the mean matched the frozen target and the sum did not. That is not a commit.

Written false. `maslow_v01254_unseated` was not created. The copy is not installed.
