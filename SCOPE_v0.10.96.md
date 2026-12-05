# Maslow v0.10.96 — Phase 2, then the prenominal pair

**Status:** implemented. Not yet run on the training machine. Not promoted. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. This is not a 99.4% result. This is not autonomous learning.

The command is `pair`. `open` is unchanged and has not been run. `prior` is unchanged. The locked checkpoint stays one block and 32 bytes. The evidence gate stays at two documents. A paraphrase is not stored. A lexicon row is not stored. An alias is not stored.

v0.10.95 trained phase 1 only. Entity went from 2 of 4 to 3 of 4. The relationship went from 0 of 4 to 3 of 4. The moved sentence named context `glen` and swapped entity `cool` with outcome `oak`. The negation was completed by the override. The side pointer was 8 of 20. Where the sentence said `daylight` and the label said `day`, the pointer named `daylight`. On `gray is the color of an overcast sky` the context was `of`.

This command runs phase 1 and phase 2. Phase 1 is 40 steps at 1e-3, the six canonical nerve assertions and the 18 lexicon assertions that do not contain `not`. Phase 2 is 40 steps at 0.3 times that rate, every nerve view and all 22 lexicon rows. The side file is still 122,011 parameters. The locked file is not written.

Three read rules are fixed. None is a parameter. `of` is closed, with `on` and `with`, so context cannot land on `of`. The object of `upon`, `on`, or `with` cannot be the entity or the outcome. `ash` in `elm upon ash is damp at wick` is that object. A temporal or weather word immediately before a noun is the context, and that noun is the entity. The pairs are `daylight`, `day`, `night`, and `overcast`. `daylight makes` is not a pair, because `makes` is closed. The lock is a logit of 40. It is not a learned weight.

After the pointer is read, `daylight` is scored as `day` and `overcast` is scored as `clouds`. Those are the v0.10.28 ledger keys, and `overcast` already maps to `clouds` elsewhere in this repository. `clouds` is not renamed to `overcast`. Renaming it would miss `sky|clouds`. The raw pointer is printed. The ledger line is the score. The alias is not written into the ledger.

The four held-out role sentences and the twenty paraphrases are scored. Improvement is not a pass condition. Reload does not open a checkpoint.

No parameter is added to the locked reader. Nothing is promoted.

A local mechanism test on an untrained checkpoint checks the prenominal pair, the adjunct object, the alias direction, that phase 2 runs, and that the locked bytes do not change. That checkpoint is not the locked reader. Its proposal counts and its timings are not the training-machine result.
