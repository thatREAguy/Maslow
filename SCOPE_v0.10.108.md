# Maslow v0.10.108 — The route score, with the side file loaded

**Status:** ran on the training machine. Not promoted. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. The side file is 122,011 parameters and is not in service. This is not a 99.4% result. This is not autonomous learning.

The command is `live`. `route` is unchanged unless `maslow_v01108_route.safetensors` exists. That file does not exist yet. `serve` is unchanged. The locked checkpoint is not overwritten.

This command trains the same side file and runs the existing 100-input route on it. The score is `LocalModel::read`, the closed classification heads. The ledger pointer is not this score. The raw pointer is not this score. The 20 of 20 ledger count is not this score. The 17 of 22 rescore is not this score. The 16 of 22 remains the untouched count.

A separate file is written only when every line below is true on that run:

1. The printed route paraphrase count is strictly above 1 of 20.
2. Structural forwards are 0 and false assertions are 0.
3. Reload shows no paraphrase standing `consistent`. A matched paraphrase may be unverified. It may not be a fact.
4. The ledger-recall median, after 200 discarded asks and 1,000 measured asks, is under 2,000 ns.
5. Routing is 100 of 100, the reader activated 40 times, and the file is the 122,011-parameter side file.

If any line fails, nothing is written and `maslow route` keeps opening v0.9.4.7. A claim of 20 of 20 is allowed only if this command prints 20 of 20. A programmed frame is not an acquired rule.

A local mechanism test checks that the locked bytes do not change. That test is not the training-machine result. An untrained checkpoint is not the route score.

The training machine loaded the side file into the existing 100-input route and scored it with `LocalModel::read`. The route paraphrase count was 1 of 20. The locked route is also 1 of 20. One is not above one. The promotion file was not written.

Structural forwards were 0. Structural semantic was 60 of 60. False assertions were 0. Consistent paraphrases were 0. Reload held. Routing was 100 of 100. The reader activated 40 times. The file was 122,011 parameters. The recall median, after 200 discarded asks and 1,000 measured asks, was 1,900 ns. That is under 2,000 ns.

Those lines held. The paraphrase line did not. The ledger count of 20 of 20 did not appear on this scorer. The raw pointer count of 9 of 20 did not appear on this scorer. The closed heads tied the locked reader.

The locked checkpoint was not written. `maslow route` still opens v0.9.4.7. A tie is not a promotion.
