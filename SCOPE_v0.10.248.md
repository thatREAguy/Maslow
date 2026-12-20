# Maslow v0.10.248 — Each sentence, one row

**Status:** ran on the training machine. This file is that log. Nothing was written. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both hashes held after the diagnostic restore.

The phase 1 copies were the start. Seed 211 digest `ef57c5e6dc177be9e8da73c58d5f97ee63b1e89b35d8ba29cfc823ebff6f11b9`. Seed 223 digest `97238b886df45b129175f162fdff59b5c5606d19aa2fef8d806fab2ffadb421b`.

## What was frozen

The same seven pairs as `group`. No pair was the operation row. The targets were frozen before either seed was changed. The seven gradients were not averaged.

| Other wording | Frozen target | Row |
|---|---|---|
| `at balder the sky is dark` | `sky\|balder\|is\|dark` | 1 entity |
| `at eyre kris is gray` | `kris\|eyre\|is\|gray` | 3 context |
| `at minn the bole is not orange` | `bole\|minn\|is not\|orange` | 3 context |
| `at hope the dart is not orange` | `dart\|hope\|is not\|orange` | 3 context |
| `at aits grass is not dark` | `grass\|aits\|is not\|dark` | 4 outcome |
| `at gorsebank leek is dark` | `leek\|gorsebank\|is\|dark` | 4 outcome |
| `at syke the grue is not black` | `grue\|syke\|is not\|black` | 4 outcome |

## What the constraint did

A decision boundary is a sentence whose mean and sum already agree, excluding the evidence sentences. Seed 211 had 75. Seed 223 had 79. Each boundary is two margins, one per pooling, so the projection saw 150 and 158. The untrained copy had 0.

A margin is used only when its value is already at least zero. The step is the loss of that one sentence, masked to its role row. The projection is feasible only when that step does not decrease any of those margins. `boundaries held false` on an infeasible line means the projection could not keep every margin. It does not mean a tuple was seen to move. An infeasible step is not applied, and the evidence line on that row is the unchanged read.

| Evidence | Seed 211 | Seed 223 |
|---|---|---|
| `at aits grass is not dark` | infeasible, 149 of 150 | infeasible, 154 of 158 |
| `at eyre kris is gray` | feasible, 150 of 150, read stayed `kris\|\|is\|gray` | feasible, 158 of 158, read stayed `kris\|\|is\|gray` |
| `at gorsebank leek is dark` | infeasible, 149 of 150 | infeasible, 153 of 158 |
| `at minn the bole is not orange` | infeasible, 147 of 150 | feasible, 158 of 158, read stayed `bole\|at\|is not\|orange` |
| `at hope the dart is not orange` | feasible, 150 of 150, read stayed `dart\|\|is not\|orange` | feasible, 158 of 158, read stayed `dart\|dart\|is not\|orange` |
| `at syke the grue is not black` | infeasible, 149 of 150 | infeasible, 151 of 158 |
| `at balder the sky is dark` | feasible, 150 of 150, read stayed `the\|balder\|is\|dark` | feasible, 158 of 158, read stayed `the\|balder\|is\|dark` |

The feasible steps were restored because the evidence did not read the frozen target. No boundary was reported as moved after a feasible step. Applied 0 on both seeds. Attempted 7 on both.

The suite broke 0 and gained 0 on both seeds, because no step was kept. The closure evidence lines match those unchanged reads. No anchor, carried row, or retained row was reported as moved.

The untrained copy attempted 7 and applied 0. Each projection held 0 of 0, which is an empty constraint set, and the raw step did not read the frozen target. The comparison is not established. That is not a taken step.

Written false. `maslow_v01248_unseated` was not created. The copy is not installed.
