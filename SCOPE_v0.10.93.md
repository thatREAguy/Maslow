# Maslow v0.10.93 — Front the context, then score the paraphrases

**Status:** implemented. Not yet run on the training machine. Not promoted. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. This is not a 99.4% result. This is not autonomous learning.

The command is `anchor`. `stage` is unchanged. `depth` is unchanged. `nerve` is unchanged. The locked checkpoint stays one block. The evidence gate stays at two documents. The lesson file stays the seven canonical rows. A view is not stored. A paraphrase is not stored.

On v0.10.92 the side file completed `oak is cool at glen` and `ivy is firm at dock`. It left `is cool at glen oak` on entity `cool`. On `cow is not firm at dock` it named context `dock` and outcome `firm`, and it read the relation as `is`. The training views still ended on the context often enough that the final word could stand in for it. This command adds one more phase-2 view, `at glen is cool oak`. The context is before `is`. The entity is the last word. The outcome stays after `is`. The outcome-first sentence `cool at glen is oak` is still not built. Phase 1 is still the six canonical assertions only.

The side file is still the second block at width 64, 119,963 parameters. Phase 1 is 40 steps at 1e-3. Phase 2 is 40 steps at 0.3 times that rate, on every view, including the new one. The margin is unchanged: 0.2, weight 0.5.

The context role also gets a fixed bias of 2, added to the logit of the content word immediately after `at`, `in`, or `by`, before the softmax. It is not a learned weight. It is not applied to the locked reader's assignment. On `is cool at glen oak` the word after `at` is `glen`. That is the labeled context. The bias does not place the entity, and it does not decide `is` against `is not`. A closed word still cannot be a content role.

The four held-out sentences are scored as before. The command prints whether the two same-order sentences, the moved sentence, and the negation were completed. None of those has to be. The twenty paraphrases from v0.10.28 are then scored either way. The historical locked score on that set was 1 of 20 exact field mappings. This command scores that same mapping, called the head, on the locked reader and on the side file. It also scores the pointer, which can only name a word that is in the sentence. The window is still 32 bytes, so a longer paraphrase is cut, as it was for that 1 of 20. A match is printed. It is not stored. It does not have to rise.

The line named relation counts a match only when relation, context, and outcome all agree. Entity is a separate count. The unlabeled sentence is printed and is not in the four. Reload does not open a checkpoint.

No parameter is added to the locked reader. Nothing is promoted.

A local mechanism test on an untrained checkpoint checks the right dislocation, the refusal to build an outcome-first sentence, the refusal to store a paraphrase, the closed-word mask, and that the locked bytes do not change. That checkpoint is not the locked reader. Its proposal counts and its timings are not the training-machine result.
