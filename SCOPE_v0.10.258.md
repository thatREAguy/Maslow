# Maslow v0.10.258 — Seed 223 broke nothing. Seed 211 still broke three

**Status:** ran on the training machine. This file is that log. Nothing was written. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both hashes held after the diagnostic restore.

The phase 1 copies were the start. Seed 211 digest `ef57c5e6dc177be9e8da73c58d5f97ee63b1e89b35d8ba29cfc823ebff6f11b9`. Seed 223 digest `97238b886df45b129175f162fdff59b5c5606d19aa2fef8d806fab2ffadb421b`.

Preservation candidates 24. Evaluation sentences 70. Decision boundaries 24 on each seed. The suite was not in the direction. Gold was not an argument of the step. The deflection lines printed `calm calm` because the command name was already the tag.

The independent retention rows used for a context update were 8 placed and 8 unplaced. That is the 16 retained rows. The gaps were 48.

## Seed 211

Solver limitations 2. No admissible move 0. Preservation failures 0. Acquisition short 2. Committed 5. Intermediate steps 3.

The kris update removed an opposing part of `-0.1304`. The kept step is longer than `field`.

| Sentence | What happened |
|---|---|
| `at aits grass is not dark` | Not a context row. Solver limitation. Margin stayed `-0.9877`. Both poolings `grass\|aits\|is not\|grass`. |
| `at eyre kris is gray` | Placed 8. Unplaced 8. Opposing part `-0.1304` removed. Scale `0.250`, length `0.5780`. Scale `1`, length `2.3119`, was not used. Margin `-0.9527` to `0.2304`. Both poolings `kris\|eyre\|is\|gray`. `field` kept length `0.5320` and margin `0.2191`. |
| `at gorsebank leek is dark` | Not a context row. Scales `1` and `0.5` were refused because `bintur is dark at fjeld` became `bintur\|fjeld\|is\|fjeld` on both poolings. Scale `0.125`, length `0.1507`, was kept. This is the `field` step. |
| `at minn the bole is not orange` | Already read after kris. Margin `0.0990`. No step. `field` recorded `0.0632`. |
| `at hope the dart is not orange` | Already read after kris. Margin `0.1063`. No step. `field` recorded `0.0808`. |
| `at syke the grue is not black` | Not a context row. Scale `0.125`, length `0.2497`. This is the `field` step. Both poolings `grue\|syke\|is not\|black`. |
| `at balder the sky is dark` | Not a context row. Solver limitation. Margin stayed `-0.8396`. Both poolings `the\|balder\|is\|dark`. |

The suite broke 3 and gained 1. `tapir` did not break. `okapi` did. The gain is the same `tahr` row.

| Sentence | Before | After |
|---|---|---|
| `numbat is gray at rinn` | `numbat\|rinn\|is\|gray` both | `numbat\|numbat\|is\|gray` both |
| `coypu is pale` | `coypu\|\|is\|pale` both | mean stayed. sum `coypu\|coypu\|is\|pale` |
| `okapi is gray` | `okapi\|\|is\|gray` both | mean stayed. sum `okapi\|okapi\|is\|gray` |

Three rows changed weights, so the log does not assign each break to one step. All three are the context pointer. The count is the same as `field`.

## Seed 223

Solver limitations 4. No admissible move 0. Preservation failures 0. Acquisition short 4. Committed 3. Intermediate steps 3.

| Sentence | What happened |
|---|---|
| `at aits grass is not dark` | Solver limitation. Margin stayed `-0.9802`. Both poolings `grass\|aits\|is not\|grass`. |
| `at eyre kris is gray` | Opposing part `-0.0705` removed. Scale `0.125`, length `0.2898`. Margin `-0.4295` to `0.0824`. Both poolings `kris\|eyre\|is\|gray`. `field` kept length `0.2770` and margin `0.0689`. |
| `at gorsebank leek is dark` | Solver limitation. Margin stayed `-0.8754`. Both poolings `leek\|gorsebank\|is\|gorsebank`. |
| `at minn the bole is not orange` | Opposing part `-0.2157` removed. No scale moved. Margin stayed `-0.9977`. Both poolings `bole\|at\|is not\|orange`. |
| `at hope the dart is not orange` | Opposing part `-0.2320` removed. The opening margin was `-0.7523`. `field` opened at `-0.6555`. Scale `0.125`, length `0.2771`, was kept. Margin to `0.0483`. Both poolings `dart\|hope\|is not\|orange`. |
| `at syke the grue is not black` | Solver limitation. Margin stayed `-0.8342`. Both poolings `grue\|syke\|is not\|grue`. The entity stayed `grue`. |
| `at balder the sky is dark` | Not a context row. Scale `0.250`, length `0.4549`. This is the `field` step. Both poolings `sky\|balder\|is\|dark`. |

The suite broke 0 and gained 1. `opal` did not break. `field` and `least` had broken it on the mean. The gain is `quagga is not blue at karst`, both poolings `quagga|karst|is not|blue`. It is not on seed 211.

## Transfer

Unsuccessful. Seed 211 gained `tahr`. Seed 223 gained `quagga`. There is no shared gain outside the evidence and the anchors.

| | `field` | `calm` |
|---|---|---|
| 211 kris length | `0.5320` | `0.5780` |
| 211 broken | `numbat`, `coypu`, `tapir` | `numbat`, `coypu`, `okapi` |
| 223 broken | `opal` on the mean | 0 |
| 223 gained | `quagga` | `quagga` |
| committed | 5 and 3 | 5 and 3 |

The probes were not trained. The stored tuples were not replaced.

## Untrained control

Decision boundaries 0, so a context update had no placed or unplaced retention gap and kept the evidence direction. Solver limitations 0. No admissible move 3. Preservation failures 4. Acquisition short 7. Committed 0. Intermediate steps 4. The comparison is established. There was no shared gain to compare.

The opening margin on grass was `-0.0405`. The field run recorded `-0.0306`. These are not the same starting reads. The four preservation failures are field holds on other evidence sentences, and every tested scale moved one of those fields. Grass, kris, leek, and grue did not move. Bole took two steps, lengths `3.7223` and `0.2777`, and stayed `at|minn||not` on the mean. Dart took one step of length `4` and stayed `at|hope||orange` on the mean. Sky took one step of length `4` and stayed `sky|balder||sky` on the mean. None read the frozen target under both poolings.

Written false. `maslow_v01258_unseated` was not created. The copy is not installed.
