# Maslow v0.10.84 — Interpretation before admission

**Status:** run on the training machine. Not promoted. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. This is not a 99.4% result. This is not autonomous learning.

`resolve` left the evidence gate at two documents. `peg` had four documents and `ann` had two. The larger count did not choose the noun.

| Check | Training-machine result |
|---|---|
| Two supported nouns in one sentence | 4 held. Both readers said `peg` and both said `yew`. Neither was admitted. |
| Different subject nouns | 1 held. The extension said `pebble` and the reader said `old`. |
| One reader named the outcome | 2. `mild` and `sour` were not subjects. `amber` and `cobalt` reached the gate. |
| Agreement, one supported noun | 3 admitted before any clarification: `flint`, `linen`, `cedar`. |
| A later line names one noun from the sentence | 3 named: `ann`, `kit`, `pebble`. Two further lines named a fact already stored. `brass` was not a subject. |

Five facts were admitted before clarification. Three were named afterward. Eight facts reconstructed twice with the checkpoint closed. Evidenced but wrong was 0. In v0.10.83 the same two wrong nouns, `peg` and `yew`, had been admitted. One lone document, one contradiction, and one unrelated pair were refused. The side reader trained for 48 updates, 958 ms. No parameter was added. Nothing is promoted.
