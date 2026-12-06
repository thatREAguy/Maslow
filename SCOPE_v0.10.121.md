# Maslow v0.10.121 — Retain a matched row

**Status:** implemented. Not yet run on the training machine. Not closed. Not promoted. The locked checkpoint is not overwritten. The v0.10.120 score stays: mean full 6 of 8, sum full 6 of 8. This is not a 99.4% result. This is not autonomous learning.

A row is retained only when both own readings match. One document is not enough. A copy does not count. Two documents make that row `consistent`. One contradiction blocks it. A miss is not retained.

An outcome exclusion for the word `not` is not added. That would be a read-time rule, and it would not give `kelp` a relation. `kelp` abstained. `puck` put `not` in the outcome slot. Those two stay misses unless the readings themselves match.

The route file is replaced only if both readings match all eight. Six retained rows do not close the path.
