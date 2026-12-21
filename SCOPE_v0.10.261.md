# Maslow v0.10.261 — The check kept lesson rows. Two suite rows still broke

**Status:** ran on the training machine. This file is that log. Nothing was written. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both hashes held after the diagnostic restore.

The phase 1 copies were the start. Seed 211 digest `ef57c5e6dc177be9e8da73c58d5f97ee63b1e89b35d8ba29cfc823ebff6f11b9`. Seed 223 digest `97238b886df45b129175f162fdff59b5c5606d19aa2fef8d806fab2ffadb421b`.

The sixteen retention rows are the `calm` rows. Preservation candidates 24. Evaluation sentences 70. The watch was 388 candidates and 227 agreed rows. Entity lengths 3:7, 4:214, 5:6. The suite was not in it. Decision boundaries began at 24.

## Seed 211

Solver limitations 4. No admissible move 0. Preservation failures 0. Acquisition short 4. Committed 3. Intermediate steps 3. Boundaries ended at 36.

| Sentence | What happened |
|---|---|
| `at aits grass is not dark` | Solver limitation. Margin stayed `-0.9877`. Both poolings `grass\|aits\|is not\|grass`. |
| `at eyre kris is gray` | Opposing part `-0.1304` removed. Scale `1` flipped 12 and the recompute held them. Scales `0.5` and `0.25` held 7 and 3, and they were not the exact read. The kept step is scale `1`, length `0.9360`, with those 12 constraints. Margin `-0.9527` to `0.0234`. Both poolings `kris\|eyre\|is\|gray`. `calm` kept length `0.5780` and margin `0.2304`. |
| `at gorsebank leek is dark` | Scales `1` and `0.5` were refused. Both made `bintur is dark at fjeld` read `bintur\|fjeld\|is\|fjeld`. Scale `0.125`, length `0.1507`, was kept. This is the `calm` step. |
| `at minn the bole is not orange` | Dot `0.0428`. The evidence direction was kept. No scale moved. Margin stayed `-0.6363`. Both poolings `bole\|\|is not\|orange`. `calm` had already read this row. |
| `at hope the dart is not orange` | Opposing part `-0.3610` removed. No scale moved. Margin stayed `-0.5546`. Both poolings `dart\|\|is not\|orange`. `calm` had already read this row. |
| `at syke the grue is not black` | Scale `1` was refused. The sum of `grass is not dark at balder` became `grass\|balder\|is not\|balder`. Scale `0.125`, length `0.2497`, was kept. This is the `calm` step. |
| `at balder the sky is dark` | Solver limitation. Margin stayed `-0.8396`. Both poolings `the\|balder\|is\|dark`. |

The 12 added rows were lesson sentences whose empty context became the entity, including `cade is black`, `cask is gray`, `caul is dark`, `cone is black`, and `dirk is black`. `the fern is green at noon` went from `fern\|noon\|is\|green` to `fern\|fern\|is\|green` on the proposal. The recompute held them. After those 12 were added, bole and dart did not move.

The suite broke 2 and gained 0. `coypu`, `okapi`, and `tahr` are not in this list.

| Sentence | Before | After |
|---|---|---|
| `numbat is gray at rinn` | `numbat\|rinn\|is\|gray` both | `numbat\|numbat\|is\|gray` both |
| `tapir is pale at fjeld` | `tapir\|fjeld\|is\|pale` both | `tapir\|tapir\|is\|pale` both |

Both copy the entity into the context. Neither sentence was in the watch.

## Seed 223

Solver limitations 4. No admissible move 0. Preservation failures 0. Acquisition short 4. Committed 3. Intermediate steps 3. Boundaries ended at 32.

| Sentence | What happened |
|---|---|
| `at aits grass is not dark` | Solver limitation. Margin stayed `-0.9802`. Both poolings `grass\|aits\|is not\|grass`. |
| `at eyre kris is gray` | Opposing part `-0.0705` removed. Scales `1` and `0.5` still flipped `burl is black at minn` after the recompute. Scale `0.125`, length `0.2898`, was kept. Margin `-0.4295` to `0.0824`. This is the `calm` step. |
| `at gorsebank leek is dark` | Solver limitation. Margin stayed `-0.8754`. Both poolings `leek\|gorsebank\|is\|gorsebank`. |
| `at minn the bole is not orange` | Opposing part `-0.2157` removed. No scale moved. Margin stayed `-0.9977`. Both poolings `bole\|at\|is not\|orange`. |
| `at hope the dart is not orange` | Opposing part `-0.2320` removed. Scale `1` flipped 9 and the recompute was not feasible. Scale `0.500`, length `0.7745`, held 6 and was kept. Margin `-0.7523` to `0.1338`. Both poolings `dart\|hope\|is not\|orange`. `calm` kept length `0.2372`. |
| `at syke the grue is not black` | Solver limitation. Margin stayed `-0.8342`. Both poolings `grue\|syke\|is not\|grue`. |
| `at balder the sky is dark` | Scales `1` and `0.5` flipped `ewer`, `kist`, and `lees`, and the recompute was not feasible. Scale `0.250`, length `0.3726`, held 2 and was kept. Margin `-0.4637` to `0.0203`. Both poolings `sky\|balder\|is\|dark`. `calm` kept length `0.4549`. |

The suite broke 0 and gained 0. `opal` did not break. `quagga` was not gained.

## Transfer

Unsuccessful. Neither seed gained a suite sentence outside the evidence and the anchors.

| | `calm` | `flip` |
|---|---|---|
| 211 committed | 5 | 3 |
| 223 committed | 3 | 3 |
| 211 broken | `numbat`, `coypu` sum, `okapi` sum | `numbat` both, `tapir` both |
| 211 gained | `tahr` | none |
| 223 gained | `quagga` | none |
| added constraints | none | 12 on 211, 8 on 223 |

The probes were not trained. The stored tuples were not replaced.

## Untrained control

The watch had 227 rows and 0 decided reads. Solver limitations 0. No admissible move 7. Preservation failures 0. Acquisition short 7. Committed 0. Intermediate steps 11. The comparison is established. There was no shared gain to compare. The opening grass margin was `-0.0317`. None of the seven read the frozen target under both poolings.

Written false. `maslow_v01261_unseated` was not created. The copy is not installed.
