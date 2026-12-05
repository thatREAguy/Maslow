# Maslow v0.10.71 — Field exposure

**Status:** implemented. The training machine has not pasted this run. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. Nothing is promoted. This is not a 99.4% result. This is not autonomous learning.

`expose` trains one side file for 24 steps. The lesson is 12 explicit assertions, 12 explicit negations, and 12 implicit sentences. The held-out words are not in that lesson. The leading checkpoint is not written. The side file is not the reader.

The score is by field. Entity, context, relation, outcome, and the full sentence are separate. Explicit relation is scored only when `is` or `not` is a token. An implicit sentence such as `hot basalt at dusk` has no copula, so its relation is not expected to be `is`. An empty relation there is the decoder's limit, not a recovered copula. Sum and mean read the same attention. Their agreement is not validation.

The score file is not an admission gate. Two external documents make `n9001 is hot at dawn` consistent without the reader. No neural proposal is stored. A field count is not a witness.

## Sandbox boundary

The sandbox file was an untrained local checkpoint. Its field counts are not the trained reader's counts. Twenty-four steps is the bound of this comparison, not a finished training run.
