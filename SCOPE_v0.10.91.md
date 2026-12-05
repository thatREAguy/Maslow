# Maslow v0.10.91 — A second block on permuted spans

**Status:** implemented. Not yet run on the training machine. Not promoted. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. This is not a 99.4% result. This is not autonomous learning.

The command is `depth`. `nerve` is unchanged. The locked checkpoint stays one block. The evidence gate stays at two documents.

On v0.10.90 a same-size side file completed the two sentences that kept the lesson order. It did not complete `is cool at glen oak`. On `cow is not firm at dock` it read the relation as `is`. On `elm upon ash is damp at wick` it proposed `upon`. This command asks whether those three misses move when the side file is deeper, when the same two-document witness is shown in more than one order, and when a closed word cannot be a role. It does not assume that they move.

The locked reader is still scored first, with the mask it already had. Storing the lesson must not change that proposal. The side file then grafts those weights and adds one block. Width stays 64. The second block is 49,728 parameters. The side file is 119,963 parameters. Both blocks train for 24 steps. The locked file is compared before and after. A changed checkpoint fails the command. The side file is not promoted.

A positive witness yields four views. The canonical sentence stays. `at {context} {entity} is {outcome}` fronts the context. `{outcome} at {context} is {entity}` fronts the outcome. `{entity} is not {outcome} at {context}` is the contrast. A witness that is already `is not` keeps `not` in every view and does not invent the opposite fact. None of those views is stored. `ann is not warm at bay` is a training sentence only. The ledger still holds `ann is warm at bay`. Held-out words do not appear in any view. The held-out moved sentence is not one of the training orders. One witness is still not a lesson.

On the side file, before the softmax, the content-role logits for a space, for punctuation, and for `at`, `is`, `not`, `upon`, and `the` are cut by `1e9`. Those words are also removed from the assignment. The operation role is not cut, so `not` can still be the relation. The locked reader's assignment is not cut this way. A side role that lands on a closed word fails the command. That check is the mask. It is not a claim that the entity is the right noun.

The line named relation counts a match only when relation, context, and outcome all agree. Entity is a separate count. The unlabeled sentence is printed and is not in the four. The command prints whether either count rose. Neither has to. Reload does not open a checkpoint. It reconstructs the witnessed lesson, and it does not reconstruct a synthetic negation.

No parameter is added to the locked reader. Nothing is promoted.

A local mechanism test on an untrained checkpoint checks the second block, the four views, the refusal to store a synthetic negation, the closed-word mask, and that the locked bytes do not change. That checkpoint is not the locked reader. Its proposal counts and its timings are not the training-machine result.
