# Maslow v0.10.74 — Role errors

**Status:** implemented. The training machine has not pasted this run. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. Nothing is promoted. This is not a 99.4% result. This is not autonomous learning.

`assign` scores the same twelve clear sentences as v0.10.73. The older `roles` command is the v0.9.4.2 field trainer and is not this benchmark. Three seeds only shuffle that lesson. Twelve is the sample, not thirty-six. No parameter is added. The leading checkpoint is not written.

The anchor rule is the comparison. The context is the word after `at`. The outcome is the word after `is` or `not`. The entity is the remaining content word. On the twelve clear sentences that rule scores full 12/12. `above anchor` is true only when a side file scores more full sentences than that. A file cannot score more than 12, so the line reports the gap. Beating the old first-word rule is not the claim.

Each seed prints three arms. The 24-step pool is the previous budget. The 48-step pool is the equal-compute control. The combined arm is 24 steps of the pool and then 24 steps on the operation query, with the content weights frozen. The polarity stage counts only when its relation score is above the 48-step pool on that same seed.

Misses are split by frame. Six sentences start with `at`. Six start with the entity. Each frame counts a correct pair, a swap of entity and context, a landing on the outcome, a landing on `at`, `is`, or `not`, or another word. The buckets cover the frame.

Six further sentences put the outcome first: `{outcome} is {entity} at {context}`. The outcome is neither the last word nor the word after `is`. The words are not in the lesson. The four probe sentences from v0.10.73 are scored again. Neither set is the clear-set line.

A rejected proposal is not a target. The score does not admit a fact. Two external documents still make `n9001 is hot at dawn` consistent without the reader.
