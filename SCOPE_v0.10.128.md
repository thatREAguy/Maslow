# Maslow v0.10.128 — Longer acquisition, same reader

**Status:** implemented. Not yet run on the training machine. Not closed. Not promoted. Promotion is disabled. The locked checkpoint is not overwritten. Step 4 stays open. The parameter count stays 70,235. No new loss term is added. No inference rule is added. This is not a 99.4% result. This is not autonomous learning.

The two strongest cells from v0.10.127 are kept. B is the even loss in the existing order. C is the slot loss in the paired order. Each cell and seed is one trajectory from the locked file. The weights are saved at 200, 400, and 800 steps without resetting the optimizer. A 200-step score on the 64-sentence suite is compared with the recorded v0.10.127 score. That comparison is printed. It is not a new claim.

The original eight are scored as the regression suite. The 64-sentence suite is scored again. A sealed holdout adds 16 pairs. Each pair uses the same entity, context, and outcome, and differs only by `is` against `is not`. Those words were not in the lesson or in the earlier suites.

The paired order stays at equal exposure. The existing order was balanced for 200 steps. It is not rebalanced. At 400 and 800 steps that order can differ by fewer than 20 rows. The model size does not change.
