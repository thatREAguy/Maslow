# Maslow v0.10.128 — Longer acquisition, same reader

**Status:** ran on the training machine. Not closed. Not promoted. Promotion stayed disabled. The locked checkpoint was not overwritten. The service file was not installed. Step 4 stays open. The parameter count stayed 70,235. No new loss term was added. No inference rule was added. This is not a 99.4% result. This is not autonomous learning.

The two strongest cells from v0.10.127 are kept. B is the even loss in the existing order. C is the slot loss in the paired order. Each cell and seed is one trajectory from the locked file. The weights are saved at 200, 400, and 800 steps without resetting the optimizer. A 200-step score on the 64-sentence suite is compared with the recorded v0.10.127 score. That comparison is printed. It is not a new claim.

The original eight are scored as the regression suite. The 64-sentence suite is scored again. A sealed holdout adds 16 pairs. Each pair uses the same entity, context, and outcome, and differs only by `is` against `is not`. Those words were not in the lesson or in the earlier suites.

The paired order stays at equal exposure. The existing order was balanced for 200 steps. It is not rebalanced. At 400 and 800 steps that order can differ by fewer than 20 rows. The model size does not change.

Every 200-step score on the 64-sentence suite matched the recorded v0.10.127 score. The counts below are mean and then sum.

| Cell | Seed | 200 | 400 | 800 |
|---|---|---|---|---|
| B even, existing | 0 | wide 55 and 54. Holdout 28 and 26. Regression 8 and 8. | wide 52 and 52. Holdout 18 and 19. Regression 6 and 7. | wide 57 and 55. Holdout 18 and 20. Regression 8 and 8. |
| B | 1 | wide 51 and 48. Holdout 20 and 20. Regression 6 and 7. | wide 48 and 46. Holdout 23 and 22. Regression 5 and 6. | wide 43 and 46. Holdout 23 and 22. Regression 4 and 4. |
| B | 2 | wide 50 and 48. Holdout 21 and 24. Regression 7 and 6. | wide 42 and 39. Holdout 17 and 20. Regression 5 and 5. | wide 45 and 43. Holdout 17 and 18. Regression 6 and 5. |
| C slot, paired | 0 | wide 43 and 43. Holdout 22 and 24. Regression 6 and 6. | wide 45 and 45. Holdout 22 and 24. Regression 7 and 6. | wide 42 and 42. Holdout 20 and 20. Regression 6 and 6. |
| C | 1 | wide 54 and 54. Holdout 18 and 20. Regression 7 and 7. | wide 49 and 48. Holdout 23 and 23. Regression 5 and 5. | wide 52 and 51. Holdout 23 and 23. Regression 7 and 5. |
| C | 2 | wide 54 and 55. Holdout 27 and 27. Regression 6 and 6. | wide 46 and 48. Holdout 27 and 28. Regression 5 and 4. | wide 47 and 46. Holdout 25 and 27. Regression 4 and 4. |

More steps did not close either suite. The best wide reading at 800 was cell B, seed 0, at 57 of 64 and 55 of 64. That is two mean points above its own 200-step score. On that same trajectory the sealed holdout went from 28 of 32 to 18 of 32. Its affirmative half became 16 of 16, and its negative half fell from 12 of 16 to 2 of 16. Cell C, seed 2, had the best holdout at 200 steps, 27 of 32 and 27 of 32, and was 25 of 32 and 27 of 32 at 800. The original eight were 8 of 8 at 200 and at 800 for cell B, seed 0, and 6 of 8 in between. Cell C, seed 2, reached 0 of 4 affirmative on that eight at 400 and at 800.

Cell B, seed 0, stayed at 3,200 positive and 3,200 negative through 800 steps. Cell B, seed 1, was 3,205 and 3,195. Cell B, seed 2, was 3,196 and 3,204. Every paired-order cell stayed equal. Nothing was admitted. The service file was not installed.
