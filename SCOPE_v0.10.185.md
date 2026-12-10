# Maslow v0.10.185 — Base

**Status:** ran on the published weights. The seated file was not read into the copy. The seated file was not rewritten. The locked checkpoint was not overwritten. No copy was installed. This is not a 99.4% result. This is not autonomous learning.

The lesson is the same 35 forms as v0.10.184. The reader is new. Seed 185. Window 64. Parameters 72,413. 2,000 steps at the full rate. The exclusivity penalty is on. Presence and polarity start at zero and train from step 0. The span term is the gate's existing pointer loss. No second span loss was added.

| Set | Decoder | Presence | Polarity |
|---|---|---|---|
| Seen forms, 35 | 21 of 35 | 31 of 35 | 35 of 35 |
| Seen `during` rows, 4 | 4 of 4 | 4 of 4 | 4 of 4 |
| Peak prior, 8 | 0 of 8 | 0 of 8 | 0 of 8 |
| Peak reserved, 8 | 2 of 8 | 2 of 8 | 3 of 8 |
| Fresh, 8 | 0 of 8 | 0 of 8 | 1 of 8 |
| Fronted, 6 | 0 of 6 | 0 of 6 | 0 of 6 |
| Original twenty | 0 of 20 | 0 of 20 | 0 of 20 |

The copy learned the 35 forms, including the four fronted lesson rows. It did not learn nouns that were not in those forms. On `during scaw the nard is gray` the entity left byte 0 (`nard|during|is|gray`). The place was still `during`, not `scaw`. The snow lesson row reads `snow|daylight|is not|green`. The twenty still score `day`, and alias was not applied. Nothing was installed.

```text
maslow.exe base
```
