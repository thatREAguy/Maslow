# Maslow v0.10.120 — Heavier operation cue

**Status:** ran on the training machine. The path did not close. Not promoted. The locked checkpoint was not overwritten. The route file was not changed. The v0.10.119 score stays: mean full 6 of 8, sum full 4 of 8. This is not a 99.4% result. This is not autonomous learning.

The close still needs both own readings on all eight sentences. Mean missed two slots. Sum missed those and also abstained on the relation for `kelp` and `gnat`. A rule that scans for `not` or fills in `is` is not added. The score path is still `point_split`.

Training is the only change. The operation cue is weighted higher, so `is` and `not` have to win on both the sum and the mean. The outcome row is trained off the word `not` on the lesson sentences. The held sentences are not in the lesson. 200 steps. 70,235 parameters. The file is copied into `route` only if both readings match, the relation field beats always predicting `is`, and two documents retain the match.

The training machine ran 200 steps. Mean full was 6 of 8. Sum full was 6 of 8. Mean relation was 7 of 8. Negation was 4 of 4. Documents were not applied. Admitted was 0. The route file was not changed. Path closed false.

`loam` and `gnat` matched on both readings. `kelp` abstained on the relation in both readings. `puck` still put `not` in the outcome slot, `puck|weir|is not|not`. The v0.10.119 mean had `kelp` correct and `loam` abstaining. This run swapped that pair. It did not move the outcome off `not`.
