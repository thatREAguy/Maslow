# Maslow v0.10.257 — Two more rows, and the entity fields stayed

**Status:** ran on the training machine. This file is that log. Nothing was written. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both hashes held after the diagnostic restore.

The phase 1 copies were the start. Seed 211 digest `ef57c5e6dc177be9e8da73c58d5f97ee63b1e89b35d8ba29cfc823ebff6f11b9`. Seed 223 digest `97238b886df45b129175f162fdff59b5c5606d19aa2fef8d806fab2ffadb421b`.

Preservation candidates 24. Evaluation sentences 70. Decision boundaries 24 on each seed. The suite was not held. Gold was not an argument of the step. The hold lines printed `field field hold` because the command name was already the tag.

## Seed 211

Solver limitations 2. No admissible move 0. Preservation failures 0. Acquisition short 2. Committed 5. Intermediate steps 3.

| Sentence | What happened |
|---|---|
| `at aits grass is not dark` | Solver limitation. Margin stayed `-0.9877`. Both poolings `grass\|aits\|is not\|grass`. Held outcome fields 4. |
| `at eyre kris is gray` | Scale `0.250`, length `0.5320`. Scale `1`, length `2.1279`, was also exact and was not used. Margin `-0.9527` to `0.2191`. Both poolings `kris\|eyre\|is\|gray`. This is the `least` step. Held context fields 4. |
| `at gorsebank leek is dark` | Scales `1` and `0.5` were refused. Both made `bintur is dark at fjeld` read `bintur\|fjeld\|is\|fjeld`. Scale `0.125`, length `0.1507`, was kept. Scale `0.250`, length `0.3014`, was also exact. Margin `-0.2407` to `0.1002`. Both poolings `leek\|gorsebank\|is\|dark`. `least` did not move this row. |
| `at minn the bole is not orange` | Already read after kris. Margin `0.0632`. No step. Both poolings `bole\|minn\|is not\|orange`. |
| `at hope the dart is not orange` | Already read after kris. Margin `0.0808`. No step. Both poolings `dart\|hope\|is not\|orange`. |
| `at syke the grue is not black` | Scale `0.125`, length `0.2497`. Scale `1`, length `1.9976`, was also exact and was not used. Margin `-0.2996` to `0.0235`. Both poolings `grue\|syke\|is not\|black`. The entity stayed `grue`. `least` did not move this row. |
| `at balder the sky is dark` | Solver limitation. Margin stayed `-0.8396`. Both poolings `the\|balder\|is\|dark`. Held entity fields 6. |

`yew` is not in the break list. Sky did not move on this seed.

The suite broke 3 and gained 1. The three breaks are the same ones `least` recorded after the same kris step. The gain is `tahr is gray at cay`, both poolings `tahr|cay|is|gray`. It is not shared.

| Sentence | Before | After |
|---|---|---|
| `numbat is gray at rinn` | `numbat\|rinn\|is\|gray` both | `numbat\|numbat\|is\|gray` both |
| `coypu is pale` | `coypu\|\|is\|pale` both | mean stayed. sum `coypu\|coypu\|is\|pale` |
| `tapir is pale at fjeld` | `tapir\|fjeld\|is\|pale` both | `tapir\|tapir\|is\|pale` both |

Three rows changed weights, so the log does not assign each break to one step. The list is the `least` list. No further named break was added.

## Seed 223

Solver limitations 4. No admissible move 0. Preservation failures 0. Acquisition short 4. Committed 3. Intermediate steps 3.

| Sentence | What happened |
|---|---|
| `at aits grass is not dark` | Solver limitation. Margin stayed `-0.9802`. Both poolings `grass\|aits\|is not\|grass`. |
| `at eyre kris is gray` | Scale `0.125`, length `0.2770`. Scale `1`, length `2.2164`, was not used. Margin `-0.4295` to `0.0689`. Both poolings `kris\|eyre\|is\|gray`. This is the `least` step. |
| `at gorsebank leek is dark` | Solver limitation. Margin stayed `-0.8754`. Both poolings `leek\|gorsebank\|is\|gorsebank`. |
| `at minn the bole is not orange` | Solver limitation. Margin stayed `-0.9973`. Both poolings `bole\|at\|is not\|orange`. |
| `at hope the dart is not orange` | Scale `0.125`, length `0.2550`. Scale `1`, length `2.0398`, was not used. Margin `-0.6555` to `0.0673`. Both poolings `dart\|hope\|is not\|orange`. `least` kept length `0.2744`. |
| `at syke the grue is not black` | Solver limitation. Margin stayed `-0.8342`. Both poolings `grue\|syke\|is not\|grue`. The entity stayed `grue` after the sky step. |
| `at balder the sky is dark` | Scale `0.250`, length `0.4549`. Scale `1`, length `1.8195`, was not used. Margin `-0.4637` to `0.1089`. Both poolings `sky\|balder\|is\|dark`. This is the `least` step. Held entity fields 6. |

After that sky step, dart still read `dart|hope|is not|orange` on both poolings. On `steer`, the same kind of step left dart reading `hope|dart|is not|orange`. Grue's entity stayed `grue`.

The suite broke 1 and gained 1. Same sentences as `least`. The break is `during clee the opal is gray`: the mean became `opal||is|gray` and the sum stayed `opal|clee|is|gray`. The gain is `quagga is not blue at karst`, both poolings `quagga|karst|is not|blue`. It is not on seed 211.

## Transfer

Unsuccessful. Seed 211 gained `tahr`. Seed 223 gained `quagga`. There is no shared gain outside the evidence and the anchors.

| | `least` | `field` |
|---|---|---|
| 211 solver limitations | 4 | 2 |
| 211 committed | 3 | 5 |
| 211 new steps | kris `0.5320` | kris `0.5320`, leek `0.1507`, grue `0.2497` |
| 223 committed | 3 | 3 |
| 223 dart length | `0.2744` | `0.2550` |
| 211 broken | 3 | 3, the same sentences |
| 223 broken | 1 | 1, the same sentence |
| entity added to grue or dart | not by a sky step | no |

The probes were not trained. The stored tuples were not replaced.

## Untrained control

Solver limitations 0. No admissible move 7. Preservation failures 0. Acquisition short 7. Committed 0. Intermediate steps 11. The comparison is established. There was no shared gain to compare. A hold count of 0 means no frozen field matched yet. Later counts mean a field matched after a step. None of the seven read the frozen target under both poolings.

| Evidence | Steps | Margin | Mean at the end |
|---|---|---|---|
| `at aits grass is not dark` | 1, length `4` | `-0.0306` to `0.2448` | `aits\|not\|\|dark` |
| `at eyre kris is gray` | 1, length `4` | `-0.0017` to `0.2206` | `at\|eyre\|\|gray` |
| `at gorsebank leek is dark` | 1, length `3.9703` | `0.1968` to `0.2499` | `at\|gorsebank\|\|dark` |
| `at minn the bole is not orange` | 1, length `4` | `0.0221` to `0.2383` | `at\|minn\|is\|not` |
| `at hope the dart is not orange` | 2, lengths `3.9842` and `0.0158` | `0.1570` to `0.2445` | `the\|hope\|is\|orange` |
| `at syke the grue is not black` | 4, lengths `3.8025`, `0.1682`, `0.0250`, `0.0037` | `-0.0395` to `0.1548` | `at\|syke\|is\|black` |
| `at balder the sky is dark` | 1, length `4` | `-0.1181` to `0.1244` | `sky\|balder\|\|dark` |

Written false. `maslow_v01257_unseated` was not created. The copy is not installed.
