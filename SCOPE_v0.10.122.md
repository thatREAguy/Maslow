# Maslow v0.10.122 — Decoder margin

**Status:** implemented. Not yet run on the training machine. Not closed. Not promoted. The locked checkpoint is not overwritten. The v0.10.121 score stays: six rows retained, two not. Mean full 6 of 8. Sum full 6 of 8. This is not a 99.4% result. This is not autonomous learning.

There is no abstain class. The relation is `is` only when the operation pointer's winning word is `is`, and `is not` only when that word is `not`. On `kelp`, both readings picked some other word. On `puck`, the outcome pointer's winning word was `not`.

Training is the only change. For every lesson sentence, the operation cue has to beat every other word on the sum score and on the mean score. The outcome span has to beat the operation span on those same two scores, and the two rows are trained not to sit on the same bytes. No token is masked at read time. The score is still `point_split`. The held sentences are not in the lesson. 200 steps. 70,235 parameters.

The file is copied into `route` only if both readings match all eight. Six retained rows do not close the path.
