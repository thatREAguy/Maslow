# Maslow v0.10.259 — The candidate list never left four letters

**Status:** ran on the training machine. This file is that log. Nothing was written. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both hashes held after the diagnostic restore.

The phase 1 copies were the start. Seed 211 digest `ef57c5e6dc177be9e8da73c58d5f97ee63b1e89b35d8ba29cfc823ebff6f11b9`. Seed 223 digest `97238b886df45b129175f162fdff59b5c5606d19aa2fef8d806fab2ffadb421b`.

Preservation candidates 24. Evaluation sentences 70. Decision boundaries 24 on each seed. Skipped 0 in every kind. The suite was not a candidate.

## The retention rows

Each kind reported distinct lengths 1. Every entity is 4 letters. The weakest-margin rule only ranked the 16 alphabetical candidates already in the bucket. It did not see a longer name.

| Kind | Rows | Context margins |
|---|---|---|
| affirmative unplaced | `apse`, `bole`, `ambo`, `axon` | `0.9946`, `0.9989`, `0.9989`, `0.9991` |
| affirmative placed | `ambo` at harrow, `agar` at balder, `ankh` at howf, `aloe` at keld | `0.1548`, `0.1667`, `0.1715`, `0.2463` |
| negative unplaced | `apse`, `ambo`, `bole`, `agar` | `0.9993`, `0.9996`, `0.9999`, `1.0000` |
| negative placed | `agar` at balder, `alum` at farrow, `ambo` at coed, `aloe` at keld | `0.1659`, `0.1666`, `0.2453`, `0.2475` |

The unplaced margins are not weak. The placed margins are smaller, and they are still length 4.

## Seed 211

Solver limitations 6. No admissible move 0. Preservation failures 0. Acquisition short 6. Committed 1. Intermediate steps 1.

| Sentence | What happened |
|---|---|
| `at aits grass is not dark` | Solver limitation. Margin stayed `-0.9877`. Both poolings `grass\|aits\|is not\|grass`. |
| `at eyre kris is gray` | Opposing part `-0.1125` removed. No scale moved. Margin stayed `-0.9527`. Both poolings `kris\|\|is\|gray`. `calm` had committed this row. |
| `at gorsebank leek is dark` | Solver limitation. Margin stayed `-0.2407`. Both poolings `leek\|gorsebank\|is\|leek`. |
| `at minn the bole is not orange` | Opposing part `-0.0231` removed. No scale moved. Margin stayed `-0.8046`. Both poolings `bole\|\|is not\|orange`. |
| `at hope the dart is not orange` | Opposing part `-0.2677` removed. No scale moved. Margin stayed `-0.7112`. Both poolings `dart\|\|is not\|orange`. |
| `at syke the grue is not black` | Solver limitation. Margin stayed `-0.2815`. Both poolings `grue\|syke\|is not\|grue`. |
| `at balder the sky is dark` | Scale `1` was refused. The mean of `kris is gray at eyre` became `at\|eyre\|is\|gray` and the sum stayed `kris\|eyre\|is\|gray`. Scale `0.500`, length `0.7621`, was kept. Margin `-0.8396` to `0.2543`. Both poolings `sky\|balder\|is\|dark`. `calm` did not move this row. |

The suite broke 2 and gained 0. `numbat`, `tapir`, and `okapi` are not in the list. `tahr` was not gained.

| Sentence | Before | After |
|---|---|---|
| `yew is dark at dusk` | `yew\|dusk\|is\|dark` both | `dark\|dusk\|is\|dark` both |
| `coypu is pale at zaga` | `coypu\|zaga\|is\|pale` both | `pale\|zaga\|is\|pale` both |

Both breaks replace the entity with the outcome. Only sky changed weights on this seed.

## Seed 223

Solver limitations 3. No admissible move 0. Preservation failures 0. Acquisition short 3. Committed 4. Intermediate steps 3.

| Sentence | What happened |
|---|---|
| `at aits grass is not dark` | Solver limitation. Margin stayed `-0.9802`. Both poolings `grass\|aits\|is not\|grass`. |
| `at eyre kris is gray` | Dot `0.6690`. The evidence direction was kept. Scale `0.250`, length `0.4679`. Margin `-0.4295` to `0.1663`. Both poolings `kris\|eyre\|is\|gray`. `calm` kept length `0.2898`. |
| `at gorsebank leek is dark` | Scale `0.500`, length `0.5659`. Margin `-0.8754` to `0.1537`. Both poolings `leek\|gorsebank\|is\|dark`. `calm` did not move this row. |
| `at minn the bole is not orange` | Opposing part `-0.6059` removed. No scale moved. Margin stayed `-0.9989`. Both poolings `bole\|at\|is not\|orange`. |
| `at hope the dart is not orange` | Opposing part `-0.3638` removed. No scale moved. Margin stayed `-0.6259`. Both poolings `dart\|dart\|is not\|orange`. `calm` had committed this row. |
| `at syke the grue is not black` | Already read after leek. Margin `0.0940`. No step. Both poolings `grue\|syke\|is not\|black`. |
| `at balder the sky is dark` | Scale `0.250`, length `0.4549`. This is the `calm` step. Both poolings `sky\|balder\|is\|dark`. |

The suite broke 0 and gained 0. `opal` did not break. `quagga` was not gained.

## Transfer

Unsuccessful. Neither seed gained a suite sentence outside the evidence and the anchors.

| | `calm` | `cover` |
|---|---|---|
| 211 committed | 5 | 1, sky only |
| 223 committed | 3 | 4 |
| 211 broken | `numbat`, `coypu`, `okapi` | `yew`, `coypu is pale at zaga` |
| 223 broken | 0 | 0 |
| 223 gained | `quagga` | none |

The probes were not trained. The stored tuples were not replaced.

## Untrained control

Solver limitations 0. No admissible move 6. Preservation failures 1. Acquisition short 7. Committed 0. Intermediate steps 13. The comparison is established. There was no shared gain to compare. The opening grass margin was `-0.0400`. None of the seven read the frozen target under both poolings. The one preservation failure was leek: after length `0.9787`, every smaller scale moved the outcome field of `at hope the dart is not orange`.

Written false. `maslow_v01259_unseated` was not created. The copy is not installed.
