# Maslow v0.10.71 — Field exposure

**Status:** run on the training machine. The protocol held. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. Nothing is promoted. This is not a 99.4% result. This is not autonomous learning. Step 4 is not completed.

`expose` trained one side file for 24 steps. The lesson was 12 explicit assertions, 12 explicit negations, and 12 implicit sentences. The held-out words were not in that lesson. The leading checkpoint was not written. The side file is not the reader. Twenty-four steps is the bound of this comparison, not a finished training run.

The score is by field. Explicit relation is scored only when `is` or `not` is a token. An implicit sentence has no copula, so its relation is not expected to be `is`. An empty relation there is the decoder's limit, not a recovered copula. Sum and mean read the same attention. Their agreement is not validation. The score file did not admit a fact. Two external documents made `n9001 is hot at dawn` consistent without the reader. No neural proposal was stored.

## Training machine

Overlap 0. Side file 70,235. Leading bytes unchanged. Always predicting `is` scores 4/8 on explicit relation.

| Decoder | Split | Entity | Context | Relation | Outcome | Full | Assertion | Negation |
|---|---|---|---|---|---|---|---|---|
| Locked mean | Explicit | 0/8 | 2/8 | 0/8 | 1/8 | 0/8 | 0/4 | 0/4 |
| Locked sum | Explicit | 0/8 | 3/8 | 0/8 | 3/8 | 0/8 | 0/4 | 0/4 |
| Side mean | Explicit | 7/8 | 8/8 | 4/8 | 3/8 | 2/8 | 3/4 | 1/4 |
| Side sum | Explicit | 8/8 | 8/8 | 1/8 | 1/8 | 1/8 | 0/4 | 1/4 |

| Decoder | Split | Entity | Context | Outcome | Fields | Relation empty | Invented |
|---|---|---|---|---|---|---|---|
| Locked mean | Implicit | 2/4 | 1/4 | 1/4 | 0/4 | 4/4 | 0/4 |
| Side mean | Implicit | 1/4 | 4/4 | 1/4 | 1/4 | 4/4 | 0/4 |

The bound sentence was entity 0/1, context 1/1, relation 1/1, outcome 1/1, full 0/1 on the side mean. The locked mean missed every bound field. Evidence was consistent. The reader did not supply it. Neural proposals admitted: 0.

The side mean relation of 4/8 is the same line as always predicting `is`. Negation was 1/4, not 0/4, and assertion was 3/4, not 4/4. That is not polarity. The byte-sum relation was 1/8. Outcome stayed at 3/8. Two full explicit sentences matched. The implicit relation stayed empty on all 4, which is the missing token, not a learned copula. Context moved. Entity and outcome on the implicit split did not. Nothing is promoted.
