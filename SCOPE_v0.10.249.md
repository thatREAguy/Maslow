# Maslow v0.10.249 — The control is not the full tuple

**Status:** ran on the training machine. This file is that log. Nothing was written. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both hashes held after the diagnostic restore.

The phase 1 copies were the start. Seed 211 digest `ef57c5e6dc177be9e8da73c58d5f97ee63b1e89b35d8ba29cfc823ebff6f11b9`. Seed 223 digest `97238b886df45b129175f162fdff59b5c5606d19aa2fef8d806fab2ffadb421b`.

## Trained seeds

The same seven frozen targets as `each`. Seed 211 had 75 decision boundaries, 150 margins. Seed 223 had 79, 158 margins. Attempted 7. Applied 0. Acquired 0. The projection results match `each`. An infeasible line means the projection refused the step. It does not mean a tuple was seen to move.

| Evidence | Seed 211 | Seed 223 |
|---|---|---|
| `at aits grass is not dark` | infeasible, 149 of 150 | infeasible, 154 of 158 |
| `at eyre kris is gray` | feasible, read stayed `kris\|\|is\|gray` | feasible, read stayed `kris\|\|is\|gray` |
| `at gorsebank leek is dark` | infeasible, 149 of 150 | infeasible, 153 of 158 |
| `at minn the bole is not orange` | infeasible, 147 of 150 | feasible, read stayed `bole\|at\|is not\|orange` |
| `at hope the dart is not orange` | feasible, read stayed `dart\|\|is not\|orange` | feasible, read stayed `dart\|dart\|is not\|orange` |
| `at syke the grue is not black` | infeasible, 149 of 150 | infeasible, 151 of 158 |
| `at balder the sky is dark` | feasible, read stayed `the\|balder\|is\|dark` | feasible, read stayed `the\|balder\|is\|dark` |

The suite broke 0 and gained 0 on both seeds. Shared gained 0.

## Untrained control

The untrained copy had 0 decision boundaries. Each projection held 0 of 0. That is an empty constraint set. The row update was kept. The full tuple was not required, and none was acquired.

Attempted 7. Applied 7. Acquired 0. The comparison is established. Acquiring the tuple is not that comparison. There was no shared gain to compare.

| Evidence | Row | Mean after the update | Sum after the update |
|---|---|---|---|
| `at aits grass is not dark` | 4 | `dark\|not\|\|not` | `grass\|grass\|\|grass` |
| `at eyre kris is gray` | 3 | `gray\|\|is\|kris` | `gray\|eyre\|\|kris` |
| `at gorsebank leek is dark` | 4 | `dark\|\|is\|dark` | `gorsebank\|gorsebank\|\|gorsebank` |
| `at minn the bole is not orange` | 3 | `not\|is\|is\|is` | `orange\|orange\|\|orange` |
| `at hope the dart is not orange` | 3 | `not\|hope\|is\|dart` | `orange\|orange\|\|orange` |
| `at syke the grue is not black` | 4 | `the\|is\|is\|black` | `black\|black\|\|black` |
| `at balder the sky is dark` | 1 | `is\|is\|is\|is` | `balder\|balder\|\|balder` |

None of those is the frozen target. Written false. `maslow_v01249_unseated` was not created. The copy is not installed.
