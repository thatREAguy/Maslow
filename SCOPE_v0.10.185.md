# Maslow v0.10.185 — Base

**Status:** ran on the published weights, then on the training machine. The seen counts match. The held-out counts do not. The training machine is the record. The seated file was not read into the copy. The seated file was not rewritten. The locked checkpoint was not overwritten. No copy was installed. This is not a 99.4% result. This is not autonomous learning.

The lesson is the same 35 forms as v0.10.184. The reader is new. Seed 185. Window 64. Parameters 72,413. 2,000 steps at the full rate. The exclusivity penalty is on. Presence and polarity start at zero and train from step 0. The span term is the gate's existing pointer loss. No second span loss was added. The same seed does not make the later steps identical on two machines.

| Set | Decoder | Presence | Polarity |
|---|---|---|---|
| Seen forms, 35 | 21 of 35 | 31 of 35 | 35 of 35 |
| Seen `during` rows, 4 | 4 of 4 | 4 of 4 | 4 of 4 |
| Peak prior, 8 | 2 of 8 | 3 of 8 | 3 of 8 |
| Peak reserved, 8 | 2 of 8 | 5 of 8 | 5 of 8 |
| Fresh, 8 | 1 of 8 | 3 of 8 | 3 of 8 |
| Fronted, 6 | 0 of 6 | 0 of 6 | 0 of 6 |
| Original twenty | 0 of 20 | 0 of 20 | 1 of 20 |

`civet is not green` and `civet is not green at kavir` were exact on every reading. The one twenty polarity hit is `the sky looks dark at night` as `sky|night|is|dark`. The snow lesson row still reads `snow|daylight|is not|green`, and the twenty still score `day`. Fronted unseen rows stayed at 0 of 6. Nothing was installed.

```text
maslow.exe base
```
