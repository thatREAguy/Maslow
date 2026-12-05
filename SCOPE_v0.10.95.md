# Maslow v0.10.95 — Phase 1 only

**Status:** implemented. Not yet run on the training machine. Not promoted. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. This is not a 99.4% result. This is not autonomous learning.

The command is `prior`. `open` is unchanged and has not been run. `anchor` is unchanged. The locked checkpoint stays one block and 32 bytes. The evidence gate stays at two documents. A paraphrase is not stored. A lexicon row is not stored.

v0.10.94 defined the 64-byte side window, the pointer score, the preposition-object bias, and the relation override, then trained both phases in one command. This command locks that read path and runs only phase 1. Phase 2 is not started.

Phase 1 is 40 steps at 1e-3. The rows are the six canonical nerve assertions, `entity is outcome at context`, and the 18 lexicon assertions that do not contain `not`. The four lexicon negations are excluded. No moved view is built. No paraphrase is a row. The side file is still the second block plus 32 position rows, 122,011 parameters. The locked file is not written.

The noun after `at`, `in`, `by`, `during`, or `while` still gets the fixed context bias, and entity and outcome stay suppressed on that noun. A sentence that contains `not` still reads `is not` at scoring time. Phase 1 does not train that polarity. If a negation matches, the match is the override plus the pointers, not a trained `not`.

The four held-out role sentences and the twenty paraphrases are scored. The paraphrase score is the pointer. A match is not stored. Improvement is not a pass condition. Reload does not open a checkpoint.

No parameter is added to the locked reader. Nothing is promoted.

A local mechanism test on an untrained checkpoint checks that phase 1 has no negation and no moved view, that phase 2 does not run, and that the locked bytes do not change. That checkpoint is not the locked reader. Its proposal counts and its timings are not the training-machine result.
