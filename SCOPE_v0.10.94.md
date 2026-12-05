# Maslow v0.10.94 — Open the window, then point at the words

**Status:** implemented. Not yet run on the training machine. Not promoted. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. This is not a 99.4% result. This is not autonomous learning.

The command is `open`. `anchor` is unchanged. `stage` is unchanged. `depth` is unchanged. `nerve` is unchanged. The locked checkpoint stays one block and 32 bytes. The evidence gate stays at two documents. The lesson file stays the seven canonical rows. A view is not stored. A paraphrase is not stored. A lexicon row is not stored.

On v0.10.93 the side file named every held-out entity and completed only the two lesson-order relationships. On `is cool at glen oak` the context was `cool` and the outcome was `glen`. The word after `at` was not the context. The negation was read as `is`. The paraphrase head was 1 of 20 on both files, on different sentences. The pointer was 0 of 20. Sentences longer than 32 bytes were cut mid-word.

The side file is the second block at width 64, plus 32 new position rows. That is 122,011 parameters. The locked file is not one of them. The new rows are initialized and trained only in the side file. Phase 1 is 40 steps at 1e-3. It is the six canonical nerve assertions plus the 18 lexicon assertions that do not contain `not`. Phase 2 is 40 steps at 0.3 times that rate. It is every nerve view, 34, plus all 22 lexicon rows. The margin is unchanged: 0.2, weight 0.5.

The lexicon rows are the original assert and negate sentences for sky, grass, snow, and sun, plus `coal is black at night` and `sky is gray in clouds`. They are not paraphrase sentences. They are not written into the ledger. The paraphrase wording stays out of the lesson.

Entity, context, and outcome on this command are pointer words. The closed classification heads are not the paraphrase score. A pointer can name only a word that is in the sentence, so `daylight` does not become `day`, and `overcast` does not become `clouds`. The window is 64 bytes on the side file, so those words are no longer sliced. The locked reader is still scored at 32 bytes.

The noun after `at`, `in`, `by`, `during`, or `while` is the preposition object. `the`, `a`, and `an` are skipped. That noun gets a fixed context bias of 2, and its entity and outcome logits are suppressed. A locative or a copula (`is`, `looks`, `appears`, `makes`, `covers`) cannot be a content role on this path. None of that is a learned weight, and none of it is applied to the locked assignment.

The relation string is the operation head after an override. If the sentence contains `not`, that class is set above the other logits and the relation is `is not`. If it contains a copula and no `not`, the relation is `is`. The head is read, and it does not get to disagree. Phase 2 cannot wash the polarity out, because the polarity is not left to the learning rate. This is a fixed rule on the side path. It is not a new parameter.

The four held-out role sentences are scored as before. The twenty paraphrases are scored by the pointer, not by the closed head. A match is printed. It is not stored. It does not have to rise. Improvement is not a pass condition.

The line named relation counts a match only when relation, context, and outcome all agree. Entity is a separate count. The unlabeled sentence is printed and is not in the four. Reload does not open a checkpoint.

No parameter is added to the locked reader. The side file adds 2,048 position parameters. Nothing is promoted.

A local mechanism test on an untrained checkpoint checks the window, the lexicon words, the refusal to store a paraphrase or a lexicon row, the relation override, the preposition object, and that the locked bytes do not change. That checkpoint is not the locked reader. Its proposal counts and its timings are not the training-machine result.
