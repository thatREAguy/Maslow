# Maslow v0.9.11.3 — Account for the attempt

**Status:** locked. No new transformer, parameter count, or memory store.

A reader training attempt spends the steps it actually ran. If the checkpoint is not accepted, the failure is written to the experience file and the weights are not kept. The same strategy is refused on the next request. `reader_training` is visible to that refusal; it is no longer ignored because the record is not `language_training`.

Accuracy, loss, and elapsed time on that record are measured. They are not assigned.

A sentence the grammar already parses uses the same admission as `serve`. `day grass is green` can be stored. `day grass is not blue` cannot. An uncertain neural reading still cannot write: a negation the reader did not distinguish stays refused.

The 70,235-parameter reader is unchanged. Teaching it assertions, questions, negations, and further sentence structures is the next experiment, not this one.
