# Maslow v0.10.109 — The route, scored by the clause and stem path

**Status:** implemented. Not yet run on the training machine. Not promoted. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. This is not a 99.4% result. This is not autonomous learning.

The command is `pipe`. `live` is unchanged. Its closed-head count stays 1 of 20. `serve` is unchanged. The locked checkpoint is not overwritten.

This command trains the same side file and runs the existing 100-input route. The fields come from the path already used by `stem` and `fit`: clause split, the color-bias pointer, the stem repair, and the predicate stem. No sentence from the route list was added as a rule. A closed head is not this score.

`fit` already counted those same twenty sentences at a ledger pointer of 20 of 20, and at a raw pointer of 9 of 20. That tally was not the route gate. This command is that tally on the route gate. The number it prints is the route number. It has not been printed yet.

A separate file, `maslow_v01109_route.safetensors`, is written only when every line below is true on that run:

1. The printed route paraphrase count is strictly above 1 of 20.
2. Structural forwards are 0 and false assertions are 0.
3. Reload shows no paraphrase standing `consistent`.
4. The ledger-recall median, after 200 discarded asks and 1,000 measured asks, is under 2,000 ns.
5. Routing is 100 of 100, the reader activated 40 times, and the file is the 122,011-parameter side file.

If any line fails, nothing is written and `maslow route` keeps opening v0.9.4.7. If the file is written, `maslow route` opens it and scores it with this same path. A claim of 20 of 20 is allowed only if this command prints 20 of 20. A programmed frame is not an acquired rule.

A local mechanism test checks that the locked bytes do not change. That test is not the training-machine result. An untrained checkpoint is not the route score.
