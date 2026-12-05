# Maslow v0.10.92 — Canonical order before the moves

**Status:** implemented. Not yet run on the training machine. Not promoted. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. This is not a 99.4% result. This is not autonomous learning.

The command is `stage`. `depth` is unchanged. `nerve` is unchanged. The locked checkpoint stays one block. The evidence gate stays at two documents. The lesson file stays the seven canonical rows. A view is not stored.

On v0.10.91 the side file completed `cow is not firm at dock` and did not complete either sentence that kept the lesson order. On `oak is cool at glen` it named entity `cool` and outcome `oak`. On `ivy is firm at dock` it named entity `firm` and outcome `ivy`. One of the four training views was `{outcome} at {context} is {entity}`. That sentence puts the outcome before `is` and the entity after `is`. This command does not build it. It also does not build `it is cool at glen for oak`. The word before `is` there is `it`, not the entity, and `for` is not a closed word. That sentence would fight the prior this command is trying to measure.

A positive witness still yields four views. The canonical sentence stays: `oak is cool at glen`. `at glen oak is cool` fronts the context and leaves the entity before `is`. `oak at glen is cool` keeps the entity first and the outcome after `is`. `oak is not cool at glen` is the contrast. A witness that is already `is not` keeps `not` in every view and does not invent the opposite fact. Its moves are `at lip yew is not pale` and `yew at lip is not pale`. None of those views is stored. Held-out words do not appear in any view. The held-out moved sentence is not one of the training orders. One witness is still not a lesson.

Phase 1 is 40 steps on the six canonical assertions only. `yew is not pale at lip` is not in that phase. The rate is the existing rate, 1e-3. Phase 2 is 40 steps at 0.3 times that rate. It sees every view, including the canonical assertions, so the prior is rehearsed while the moves and the negations are introduced. The side file is still grafted from the locked weights. Width stays 64. The second block is 49,728 parameters. The side file is 119,963 parameters. The locked file is compared before and after. A changed checkpoint fails the command. The side file is not promoted.

The added term is a hinge on pointer mass. It adds no parameter. For the entity role, the mass on the outcome span has to stay below the mass on the entity span by 0.2. For the outcome role, the mass on the entity span has to stay below the mass on the outcome span by 0.2. The hinge is multiplied by 0.5 and added to the closed loss. The closed mask is unchanged. The operation role is not in the hinge, so `not` can still be the relation. The locked reader's assignment is not trained this way.

The line named relation counts a match only when relation, context, and outcome all agree. Entity is a separate count. The unlabeled sentence is printed and is not in the four. The command prints whether either count rose. Neither has to. Reload does not open a checkpoint. It reconstructs the witnessed lesson, and it does not reconstruct a synthetic negation.

No parameter is added to the locked reader. Nothing is promoted.

A local mechanism test on an untrained checkpoint checks the two phases, the four views, the refusal to build an outcome-first sentence, the refusal to store a synthetic negation, the closed-word mask, and that the locked bytes do not change. That checkpoint is not the locked reader. Its proposal counts and its timings are not the training-machine result.
