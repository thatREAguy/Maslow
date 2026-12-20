# Maslow v0.10.243 — Corrective acquisition

**Status:** ran on the training machine. That log is the record. The displacement was not applied. Nothing was written. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both held.

The phase 1 copies were the start. Seed 211 digest `ef57c5e6dc177be9e8da73c58d5f97ee63b1e89b35d8ba29cfc823ebff6f11b9`. Seed 223 digest `97238b886df45b129175f162fdff59b5c5606d19aa2fef8d806fab2ffadb421b`.

One carried row. `bintur is dark at fjeld` stayed `bintur|fjeld|is|dark` because the step was not applied. Lesson false.

Sixteen retained rows. Four kinds. Four entities in each kind. Protected rows 18, with the carried row and the anchor.

| Pair | Decision |
|---|---|
| `the civet is gray at butte` / `at butte the civet is gray` | Already read `civet\|butte\|is\|gray`. Not a correction. |
| `the kudu is not white at gulch` / `at gulch the kudu is not white` | Not corroborated. |
| `at ridge the saiga is dark` / `the saiga is dark at ridge` | Corroborated `saiga\|ridge\|is\|dark`. The gap is the second sentence. |

The anchor was not a loss row. The probe `saiga is not dark at ridge` was not a loss row. Gold was not an argument. Magnitude `0.01`.

One hundred forty-four role margins. Seed 211 loss `3.149226`. Raw violations 64 of 144. Displacement held 139 of 144. Applied false. Seed 223 loss `0.000919`. Raw violations 65 of 144. Displacement held 131 of 144. Applied false.

No weight moved. Broken 0 and gained 0 on both seeds. Seed 211 still reads the gap as `saiga|saiga|is|dark`. Seed 223 already reads `saiga|ridge|is|dark`. Neither probe replaced a stored tuple.

Shared gained 0. Written false. The joint system was not feasible, so the correction did not reach the weights.

```text
maslow.exe correct
```
