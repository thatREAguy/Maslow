# Maslow v0.10.262 — There was no unseen wording both seeds miss

**Status:** ran on the training machine. This file is that log. Nothing was written. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both hashes held after the diagnostic restore.

The phase 1 copies were the start. Seed 211 digest `ef57c5e6dc177be9e8da73c58d5f97ee63b1e89b35d8ba29cfc823ebff6f11b9`. Seed 223 digest `97238b886df45b129175f162fdff59b5c5606d19aa2fef8d806fab2ffadb421b`.

The sixteen retention rows are the `calm` rows. Preservation candidates 24. Evaluation sentences 70. The watch was 227 agreed rows. Entity lengths 3:7, 4:214, 5:6.

## The hold

A lesson sentence was eligible only when it contained the frozen tuple, was not the anchor or the loss, and both seeds missed it. A sentence one seed already read was skipped. Gold did not choose it.

| Frozen tuple | Grounded lesson wordings | Already read by at least one seed | Held |
|---|---|---|---|
| `grass\|aits\|is not\|dark` | 0 | 0 | none |
| `kris\|eyre\|is\|gray` | 3 | 3 | none |
| `leek\|gorsebank\|is\|dark` | 1 | 1 | none |
| `bole\|minn\|is not\|orange` | 2 | 2 | none |
| `dart\|hope\|is not\|orange` | 2 | 2 | none |
| `grue\|syke\|is not\|black` | 2 | 2 | none |
| `sky\|balder\|is\|dark` | 3 | 3 | none |

Held 0. There was no same wording to compare. The log does not name those sentences, and it does not say that both seeds already read them. "Already read" means at least one seed matched the frozen tuple on both poolings.

## The transaction

With nothing held, the step was the `flip` step.

Seed 211. Solver limitations 4. Committed 3. Boundaries ended at 36.

| Sentence | What happened |
|---|---|
| `at aits grass is not dark` | Solver limitation. Margin stayed `-0.9877`. Both poolings `grass\|aits\|is not\|grass`. |
| `at eyre kris is gray` | Scale `1`, length `0.9360`, 12 lesson rows added. Margin `-0.9527` to `0.0234`. |
| `at gorsebank leek is dark` | Scale `0.125`, length `0.1507`. |
| `at minn the bole is not orange` | Solver limitation. Margin stayed `-0.6363`. Both poolings `bole\|\|is not\|orange`. |
| `at hope the dart is not orange` | Solver limitation. Margin stayed `-0.5546`. Both poolings `dart\|\|is not\|orange`. |
| `at syke the grue is not black` | Scale `0.125`, length `0.2497`. |
| `at balder the sky is dark` | Solver limitation. Margin stayed `-0.8396`. Both poolings `the\|balder\|is\|dark`. |

The suite broke 2 and gained 0. `numbat is gray at rinn` and `tapir is pale at fjeld` both went from the place to the entity, on both poolings.

Seed 223. Solver limitations 4. Committed 3. Boundaries ended at 32.

| Sentence | What happened |
|---|---|
| `at aits grass is not dark` | Solver limitation. Margin stayed `-0.9802`. |
| `at eyre kris is gray` | Scale `0.125`, length `0.2898`. Margin `-0.4295` to `0.0824`. |
| `at gorsebank leek is dark` | Solver limitation. Margin stayed `-0.8754`. Both poolings `leek\|gorsebank\|is\|gorsebank`. |
| `at minn the bole is not orange` | Solver limitation. Margin stayed `-0.9977`. Both poolings `bole\|at\|is not\|orange`. |
| `at hope the dart is not orange` | Scale `0.500`, length `0.7745`, 6 lesson rows added. Margin `-0.7523` to `0.1338`. |
| `at syke the grue is not black` | Solver limitation. Margin stayed `-0.8342`. Both poolings `grue\|syke\|is not\|grue`. |
| `at balder the sky is dark` | Scale `0.250`, length `0.3726`, 2 lesson rows added. Margin `-0.4637` to `0.0203`. |

The suite broke 0 and gained 0.

## Transfer

Unsuccessful. Neither seed gained a suite sentence outside the evidence and the anchors. Shared wording 0.

## Untrained control

Solver limitations 0. No admissible move 7. Preservation failures 0. Acquisition short 7. Committed 0. Intermediate steps 10. The comparison is established. There was no shared gain to compare. The opening grass margin was `-0.0406`. None of the seven read the frozen target under both poolings.

Written false. `maslow_v01262_unseated` was not created. The copy is not installed.
