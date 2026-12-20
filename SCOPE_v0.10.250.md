# Maslow v0.10.250 — The target span is in the constraint

**Status:** ran on the training machine. This file is that log. Nothing was written. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both hashes held after the diagnostic restore.

The phase 1 copies were the start. Seed 211 digest `ef57c5e6dc177be9e8da73c58d5f97ee63b1e89b35d8ba29cfc823ebff6f11b9`. Seed 223 digest `97238b886df45b129175f162fdff59b5c5606d19aa2fef8d806fab2ffadb421b`.

The same seven frozen targets. `projection infeasible` means the joint constraint refused the step. It does not mean a tuple was seen to move. The evidence line on that row is the unchanged read.

## Seed 211

Attempted 7. Applied 1. Acquired 1. One sentence was kept.

| Evidence | Result |
|---|---|
| `at aits grass is not dark` | infeasible, 159 of 160. gaps 10. preservation 150 |
| `at eyre kris is gray` | acquired. scale 0.25. step 6.940374. held 160 of 160. read `kris\|eyre\|is\|gray` |
| `at gorsebank leek is dark` | infeasible, 158 of 160. gaps 8. preservation 152 |
| `at minn the bole is not orange` | infeasible, 162 of 166. gaps 14. preservation 152 |
| `at hope the dart is not orange` | infeasible, 160 of 166. gaps 14. preservation 152 |
| `at syke the grue is not black` | infeasible, 163 of 164. gaps 12. preservation 152 |
| `at balder the sky is dark` | infeasible, 161 of 162. gaps 10. preservation 152 |

The kept sentence was added to the later constraints, which is why preservation went from 150 to 152. The suite broke 0 and gained 0. The other six evidence reads were unchanged at the end.

## Seed 223

Attempted 7. Applied 0. Acquired 0.

| Evidence | Result |
|---|---|
| `at aits grass is not dark` | infeasible, 164 of 168 |
| `at eyre kris is gray` | feasible, 168 of 168. step 0.288600. the decoder stayed `kris\|\|is\|gray` |
| `at gorsebank leek is dark` | infeasible, 159 of 166 |
| `at minn the bole is not orange` | infeasible, 171 of 172 |
| `at hope the dart is not orange` | infeasible, 171 of 172 |
| `at syke the grue is not black` | infeasible, 162 of 170 |
| `at balder the sky is dark` | infeasible, 167 of 168 |

The one feasible step did not change the read. The smaller scales of that step were also short of the decoder. The suite broke 0 and gained 0. Shared gained 0.

## Untrained control

Attempted 7. Applied 7. Acquired 0. Every target gap held. Preservation was 0. Scale 1 on each. The comparison is established. There was no shared gain to compare.

| Evidence | Mean after the update | Sum after the update |
|---|---|---|
| `at aits grass is not dark` | `dark\|at\|is not\|dark` | `grass\|grass\|\|dark` |
| `at eyre kris is gray` | `gray\|eyre\|\|gray` | `gray\|eyre\|\|gray` |
| `at gorsebank leek is dark` | `dark\|at\|is\|dark` | `gorsebank\|gorsebank\|\|dark` |
| `at minn the bole is not orange` | `orange\|minn\|is\|not` | `orange\|minn\|\|orange` |
| `at hope the dart is not orange` | `orange\|hope\|\|orange` | `orange\|hope\|\|orange` |
| `at syke the grue is not black` | `black\|syke\|\|black` | `black\|syke\|\|black` |
| `at balder the sky is dark` | `sky\|balder\|\|sky` | `sky\|balder\|\|dark` |

None of those is the frozen tuple. Written false. `maslow_v01250_unseated` was not created. The copy is not installed.
