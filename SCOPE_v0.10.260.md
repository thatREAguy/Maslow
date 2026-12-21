# Maslow v0.10.260 — Lengths 3, 4, and 5 were kept. The suite got worse

**Status:** ran on the training machine. This file is that log. Nothing was written. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both hashes held after the diagnostic restore.

The phase 1 copies were the start. Seed 211 digest `ef57c5e6dc177be9e8da73c58d5f97ee63b1e89b35d8ba29cfc823ebff6f11b9`. Seed 223 digest `97238b886df45b129175f162fdff59b5c5606d19aa2fef8d806fab2ffadb421b`.

Preservation candidates 24. Evaluation sentences 70. Decision boundaries 24 on each seed. The suite was not a candidate. A bucket past 64 was not cut.

## The pool

The first number is the first content word, not the entity. A placed sentence can start with the place.

| Kind | Candidates | First-word lengths | Agreed entities | Agreed lengths |
|---|---|---|---|---|
| affirmative unplaced | 150 | 3:5, 4:126, 5:3, 6:6, 7:4, 8:3, 9:3 | 88 | 3:2, 4:83, 5:3 |
| affirmative placed | 234 | 3:9, 4:204, 5:6, 6:8, 7:4, 8:3 | 84 | 3:3, 4:79, 5:2 |
| negative unplaced | 134 | 3:5, 4:125, 5:2, 6:2 | 84 | 3:2, 4:80, 5:2 |
| negative placed | 118 | 3:5, 4:110, 5:3 | 87 | 3:2, 4:83, 5:2 |

No agreed entity was longer than 5. The first-word lengths of 6 and above did not become a shared reading. Each kind kept 3 distinct lengths. One placed row was skipped in each placed kind.

| Kind | Kept | Context margin |
|---|---|---|
| affirmative unplaced | `hove` 4, `sun` 3, `dulse` 5, `apse` 4 | `0.9277`, `1.0000`, `1.0000`, `0.9946` |
| affirmative placed | `huck` at mossbank 4, `dulse` at cinder 5, `yew` at dusk 3, `axon` at tarnish 4 | `0.0579`, `0.1075`, `0.2496`, `0.0968` |
| negative unplaced | `hove` 4, `sky` 3, `dulse` 5, `eyas` 4 | `0.9969`, `1.0000`, `1.0000`, `0.9972` |
| negative placed | `knur` at dalloway 4, `dulse` at ings 5, `sun` at aits 3, `dart` at brackenly 4 | `0.1082`, `0.2472`, `0.2492`, `0.1109` |

The unplaced margins are still near 1. The placed margins include `0.0579` and `0.0968`. The lesson sentence `the yew is dark at dusk` was kept. That string is not the suite sentence `yew is dark at dusk`.

## Seed 211

Solver limitations 4. No admissible move 0. Preservation failures 0. Acquisition short 4. Committed 3. Intermediate steps 2.

| Sentence | What happened |
|---|---|
| `at aits grass is not dark` | Solver limitation. Margin stayed `-0.9877`. Both poolings `grass\|aits\|is not\|grass`. |
| `at eyre kris is gray` | Opposing part `-0.0343` removed. Scale `0.250`, length `0.4928`. Margin `-0.9527` to `0.1425`. Both poolings `kris\|eyre\|is\|gray`. `calm` kept length `0.5780`. |
| `at gorsebank leek is dark` | Solver limitation. Margin stayed `-0.2407`. Both poolings `leek\|gorsebank\|is\|leek`. `calm` had committed this row. |
| `at minn the bole is not orange` | Opposing part `-0.5157` removed. Scales `1` and `0.5` were refused. Both made `at eyre kris is gray` read `kris\|gray\|is\|gray`. Scale `0.125`, length `0.3511`, was kept. Margin `-0.0278` to `0.2437`. Both poolings `bole\|minn\|is not\|orange`. |
| `at hope the dart is not orange` | Already read after that step. Margin `0.2055`. No step. Both poolings `dart\|hope\|is not\|orange`. |
| `at syke the grue is not black` | Solver limitation. Margin stayed `-0.2815`. Both poolings `grue\|syke\|is not\|grue`. |
| `at balder the sky is dark` | Solver limitation. Margin stayed `-0.8396`. Both poolings `the\|balder\|is\|dark`. |

The suite broke 4 and gained 1. `yew is dark at dusk` is not in the list. The gain is `tahr is gray at cay`.

| Sentence | Before | After |
|---|---|---|
| `numbat is gray at rinn` | `numbat\|rinn\|is\|gray` both | `numbat\|numbat\|is\|gray` both |
| `coypu is pale` | `coypu\|\|is\|pale` both | `coypu\|coypu\|is\|pale` both |
| `okapi is gray` | `okapi\|\|is\|gray` both | `okapi\|okapi\|is\|gray` both |
| `tapir is pale at fjeld` | `tapir\|fjeld\|is\|pale` both | `tapir\|tapir\|is\|pale` both |

All four copy the entity into the context. On `calm`, `coypu` and `okapi` failed on the sum only, and `tapir` did not fail.

## Seed 223

Solver limitations 4. No admissible move 0. Preservation failures 0. Acquisition short 4. Committed 3. Intermediate steps 2.

| Sentence | What happened |
|---|---|
| `at aits grass is not dark` | Solver limitation. Margin stayed `-0.9802`. Both poolings `grass\|aits\|is not\|grass`. |
| `at eyre kris is gray` | Dot `0.7707`. The evidence direction was kept. Scale `0.250`, length `0.3952`. Margin `-0.4295` to `0.0702`. Both poolings `kris\|eyre\|is\|gray`. |
| `at gorsebank leek is dark` | Solver limitation. Margin stayed `-0.8754`. Both poolings `leek\|gorsebank\|is\|gorsebank`. |
| `at minn the bole is not orange` | Opposing part `-0.6822` removed. No scale moved. Margin stayed `-0.9978`. Both poolings `bole\|at\|is not\|orange`. |
| `at hope the dart is not orange` | Already read. Margin `0.0202`. No step. Both poolings `dart\|hope\|is not\|orange`. |
| `at syke the grue is not black` | Solver limitation. Margin stayed `-0.8342`. Both poolings `grue\|syke\|is not\|grue`. |
| `at balder the sky is dark` | Scale `0.250`, length `0.4615`. Margin `-0.4637` to `0.1164`. Both poolings `sky\|balder\|is\|dark`. |

The suite broke 0 and gained 0. `opal` did not break. `quagga` was not gained.

## Transfer

Unsuccessful. Seed 211 gained `tahr`. Seed 223 gained nothing.

| | `calm` | `reach` |
|---|---|---|
| 211 committed | 5 | 3 |
| 223 committed | 3 | 3 |
| 211 broken | 3 | 4, both poolings |
| 223 broken | 0 | 0 |
| 223 gained | `quagga` | none |
| agreed entity lengths | not measured | 3, 4, and 5 only |

The probes were not trained. The stored tuples were not replaced.

## Untrained control

Solver limitations 0. No admissible move 7. Preservation failures 0. Acquisition short 7. Committed 0. Intermediate steps 9. The comparison is established. There was no shared gain to compare. The opening grass margin was `-0.0381`. None of the seven read the frozen target under both poolings.

Written false. `maslow_v01260_unseated` was not created. The copy is not installed.
