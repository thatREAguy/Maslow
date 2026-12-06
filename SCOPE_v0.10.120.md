# Maslow v0.10.120 — Heavier operation cue

**Status:** implemented. Not yet run on the training machine. Not closed. Not promoted. The locked checkpoint is not overwritten. The v0.10.119 score stays: mean full 6 of 8, sum full 4 of 8. This is not a 99.4% result. This is not autonomous learning.

The close still needs both own readings on all eight sentences. Mean missed two slots. Sum missed those and also abstained on the relation for `kelp` and `gnat`. A rule that scans for `not` or fills in `is` is not added. The score path is still `point_split`.

Training is the only change. The operation cue is weighted higher, so `is` and `not` have to win on both the sum and the mean. The outcome row is trained off the word `not` on the lesson sentences. The held sentences are not in the lesson. 200 steps. 70,235 parameters. The file is copied into `route` only if both readings match, the relation field beats always predicting `is`, and two documents retain the match.
