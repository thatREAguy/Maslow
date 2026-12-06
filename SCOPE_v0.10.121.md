# Maslow v0.10.121 — Retain a matched row

**Status:** ran on the training machine. Six matched rows were retained. The path did not close. Not promoted. The locked checkpoint was not overwritten. The route file was not changed. The v0.10.120 score stays: mean full 6 of 8, sum full 6 of 8. This is not a 99.4% result. This is not autonomous learning.

A row is retained only when both own readings match. One document is not enough. A copy does not count. Two documents make that row `consistent`. One contradiction blocks it. A miss is not retained.

An outcome exclusion for the word `not` is not added. That would be a read-time rule, and it would not give `kelp` a relation. `kelp` abstained. `puck` put `not` in the outcome slot. Those two stay misses unless the readings themselves match.

The route file is replaced only if both readings match all eight. Six retained rows do not close the path.

The training machine retained `brine`, `loam`, `gnat`, `wren`, `vole`, and `moth`. `kelp` abstained on the relation in both readings and was not retained. `puck` was `puck|weir|is not|not` in both readings and was not retained. Documents applied true. Admitted 6. Reload blocked all 6. Path closed false. The route file was not changed.
