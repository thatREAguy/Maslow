# Maslow v0.10.122 — Decoder margin

**Status:** ran on the training machine. The path did not close. Not promoted. The locked checkpoint was not overwritten. The route file was not changed. The v0.10.121 score stays: six rows retained, two not, mean full 6 of 8, sum full 6 of 8. This is not a 99.4% result. This is not autonomous learning.

There is no abstain class. The relation is `is` only when the operation pointer's winning word is `is`, and `is not` only when that word is `not`. On `kelp`, both readings picked some other word. On `puck`, the outcome pointer's winning word was `not`.

Training is the only change. For every lesson sentence, the operation cue has to beat every other word on the sum score and on the mean score. The outcome span has to beat the operation span on those same two scores, and the two rows are trained not to sit on the same bytes. No token is masked at read time. The score is still `point_split`. The held sentences are not in the lesson. 200 steps. 70,235 parameters.

The file is copied into `route` only if both readings match all eight. Six retained rows do not close the path.

The training machine ran 200 steps. Mean full was 5 of 8. Sum full was 5 of 8. Mean relation was 6 of 8, still above always predicting `is` at 4 of 8. Negation was 3 of 4. Documents were not applied. Admitted was 0. The route file was not changed. Path closed false.

`kelp` still abstained on the relation in both readings. `puck` was still `puck|weir|is not|not` in both readings. `loam` matched on the mean and abstained on the sum. `wren` matched on the sum, and the mean reading dropped `not`, `wren|kiln|is|blue`. The margin did not move the two open rows, and it moved two rows that had matched.
