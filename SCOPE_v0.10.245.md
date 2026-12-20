# Maslow v0.10.245 — Context-row update

**Status:** ran on the training machine. That log is the record. Row 3 was applied. Nothing was written. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both held before and after.

The phase 1 copies were the start. Seed 211 digest `ef57c5e6dc177be9e8da73c58d5f97ee63b1e89b35d8ba29cfc823ebff6f11b9`. Seed 223 digest `97238b886df45b129175f162fdff59b5c5606d19aa2fef8d806fab2ffadb421b`.

One carried row. `bintur is dark at fjeld` stayed `bintur|fjeld|is|dark`. Lesson false. The carried line was not reported as moved.

Sixteen retained rows. Four kinds. Four entities in each kind. Protected rows 18, with the carried row and the anchor. None of the sixteen was reported as moved. The five negatives that `spare` flipped to `is` stayed `is not`.

| Pair | Decision |
|---|---|
| `the civet is gray at butte` / `at butte the civet is gray` | Already read `civet\|butte\|is\|gray`. Not a correction. |
| `the kudu is not white at gulch` / `at gulch the kudu is not white` | Not corroborated. |
| `at ridge the saiga is dark` / `the saiga is dark at ridge` | Corroborated `saiga\|ridge\|is\|dark`. The gap is the second sentence. |

Seed 211 read the gap as `saiga|saiga|is|dark` on both poolings. The only differing field was the context. Seed 223 already read `saiga|ridge|is|dark` on both. The step was allowed.

The anchor was not a loss row. The probe `saiga is not dark at ridge` was not a loss row. Gold was not an argument. Magnitude `0.01`. One step. The printed loss is the loss before that step. The hinge was not used.

`role_q` is one tensor, shape `(5, 64)`. Only row 3 was written. That row is the context query.

| Seed | Loss before the step | Row 3 applied |
|---|---|---|
| 211 | 3.149226 | true |
| 223 | 0.000919 | true |

Seed 211 then read the gap as `saiga|ridge|is|dark` on both poolings. Seed 223 still did. The anchor was not reported as moved. Broken 0 on both seeds. No suite row dropped `not`.

Seed 211 gained three suite sentences. Seed 223 gained 0. Shared gained 0.

| Seed 211 gain | Read |
|---|---|
| `tenrec is pale at sike` | `tenrec\|sike\|is\|pale` |
| `quokka is not white at carr` | `quokka\|carr\|is not\|white` |
| `quoll is not blue at jebel` | `quoll\|jebel\|is not\|blue` |

The probe was not a stored tuple. Seed 211 read `saiga is not dark at ridge` as `saiga|ridge|is not|saiga`. Seed 223 read it as `saiga|ridge|is not|dark`. Neither replaced a stored tuple.

The untrained copy applied row 3. Its loss before the step was `35.825729`. There was no shared gain to compare.

Shared gained 0. Written false. The diagnostic call restored the phase 1 copies. `maslow_v01245_unseated` was not created.

The mask did the preservation the hinge did not. It did not make a new both-hit that both seeds were missing. Seed 223 was already right on the gap and gained nothing on the suite.

```text
maslow.exe narrow
```
