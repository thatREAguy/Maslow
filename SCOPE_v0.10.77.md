# Maslow v0.10.77 — Polarity beside assignment

**Status:** implemented. The training machine has not pasted this run. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. Nothing is promoted. This is not a 99.4% result. This is not autonomous learning.

`polar` keeps the v0.10.76 masked weights and greedy assignment as the reference. `point_assign` still maps its operation token directly. This command does not change that recorded path. It scores the pointer again through the earlier sentence guard: `not` counts only when the sentence contains `not`, and `is` counts only when the sentence contains `is` and does not contain `not`. A mismatch is empty, not a guessed polarity.

The structural reading does not use the pointer. A sentence containing `not` is `is not`. A sentence containing `is` and not `not` is `is`. Anything else is empty. That reading is a baseline for these explicit sentences. It is not neural learning, and a full sentence that uses it is not a neural result.

The mixed lesson now has 36 rows, the same length as the standard lesson. Eighteen are familiar and eighteen move the outcome. Assertions and negations are equal. It is scored with greedy assignment and with joint assignment, not only with independent selection.

Six further sentences keep a familiar frame and add one adjective, so four content words remain after `at`, `is`, and `not`. The anchor rule scores full 0/6 on them, because the leftover word is no longer unique. Six conventional reorderings use `{entity} is {outcome} at {context}`. The anchor rule can still read those, because the outcome follows `is` or `not` and the context follows `at`. They are not a measure of general language.

`rejected.txt` is read. A rejected line cannot be a lesson sentence, and it is not written into the ledger. The twelve clear sentences remain the line. No parameter is added. The leading checkpoint is not written.
