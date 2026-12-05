# Maslow v0.10.97 — Close the verb, then the copula complement

**Status:** implemented. Not yet run on the training machine. Not promoted. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. This is not a 99.4% result. This is not autonomous learning.

The command is `probe`. `pair` and `open` are unchanged. The locked checkpoint stays one block and 32 bytes. The evidence gate stays at two documents. A paraphrase is not stored. A lexicon row is not stored. An alias is not stored. A promotion gate is not this command.

v0.10.96 ran phase 2. The role line stayed at entity 3 of 4 and relationship 3 of 4. The moved sentence named context `glen` and swapped `cool` with `oak`. The raw pointer was 7 of 20. The ledger pointer was 18 of 20. The misses were entity `lasts` on `the sky looks blue while the day lasts`, and entity `dark` with outcome `sky` on `night makes the sky dark`. On the unlabeled sentence the entity was `damp` and the outcome was `elm`.

This command keeps that read and adds three locks. None is a parameter. `lasts`, `remains`, and `stays` are closed, so a clause-final verb cannot be the entity. `how` is closed with them, because `is how` is not a complement. In `makes the`, the word before `makes` is the context, the noun after `the` is the entity, and the next word is the outcome. For `is`, `looks`, and `appears`, the complement is the outcome, and the noun before the copula is the entity. An adjunct object and a locative object are skipped on that walk. A sentence that begins with the copula takes the noun after the prepositional phrase as the entity. A complement followed by `of` is not the outcome. The word before that copula is, and the prenominal noun stays the entity. A complement followed by another copula is not the outcome. `makes` and `covers` are not that copula rule. The chosen role is closed to every other word.

The score file marks the unlabeled entity as `none`. This command does not change that file. It prints a separate five-sentence count that expects `elm` on `elm upon ash is damp at wick`. That count is not a pass condition. The twenty paraphrases are scored raw and after the alias. Improvement is not a pass condition. Reload does not open a checkpoint.

No parameter is added to the locked reader. The side file stays 122,011 parameters. Nothing is promoted.

A local mechanism test on an untrained checkpoint checks the three frames, that the locked bytes do not change, and that no alias is stored. That checkpoint is not the locked reader. Its proposal counts and its timings are not the training-machine result.
