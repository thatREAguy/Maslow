# Maslow v0.10.235 — Why

**Status:** ran on the training machine. That log is the record. This command did not train. Each step was restored. Nothing was written. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both held.

The loss is the agreed read `okapi|puna|is|gray`. Gold was not an argument. No larger magnitude was tried.

| Role | Seed 211 grad | Seed 223 grad | Cosine |
|---|---|---|---|
| entity | 1.059287 | 8.044554 | -0.103865 |
| copula | 1.805942 | 0.022224 | 0.019154 |
| context | 0.000003 | 0.021461 | -0.119690 |
| outcome | 0.047035 | 5.310819 | -0.052923 |
| polarity | 0.814941 | 0.040841 | -0.022034 |

The directions do not agree. Every cosine is near zero.

| Seed | Magnitude | Entity | Context | Relation | Outcome | Both gained |
|---|---|---|---|---|---|---|
| 211 | 0.0025 | 0 | 0 | 0 | 0 | 0 |
| 211 | 0.01 | 1 | 0 | 0 | 0 | 0 |
| 223 | 0.0025 | 1 | 0 | 2 | 0 | 0 |
| 223 | 0.01 | 3 | 0 | 2 | 0 | 2 |

Context changed on 0 sentences at both magnitudes. Seed 211 already reads `quokka` as the entity and also as the context. Carr stays at `0.0001`. The context gradient cannot move that.

Seed 223 at `0.01` moved the entity on `quokka is not white` from `is` to `quokka`, and on `quokka is not white at carr` from `white` to `quokka`. Those are the two both-hits. The context on the placed line was already `carr`.

The watched controls did not become both-hits. On seed 223, `numbat is gray` and `numbat is gray at rinn` gained `is` in the relation and kept the wrong entity `gray`. `silt is not white` stayed `white||is not|white`. `tenrec is pale at sike` stayed `tenrec|tenrec|is|pale`.

Phase 2 is not closed.

```text
maslow.exe why
```
