# Maslow v0.10.241 — Constrained evidence step

**Status:** locked. This is not a run. Nothing is trained. Nothing is written by this lock. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

The checks in `SCOPE_v0.10.221.md` are not changed. No parameter is added. `loss_sign` is not changed. Gold is not an argument.

The retention sentences are lesson sentences that are not in the evaluation set and not in the outside evidence. Up to two stable readings are frozen in each of four kinds: affirmative unplaced, affirmative placed, negative unplaced, and negative placed. The frozen tuple is the reader's own agreed read. The lesson label is not the target. A kind with no stable read blocks the step.

The evidence gradient is `loss_sign` on the corroborated outside rows only. Before the step, that gradient is projected so it is not opposed to each retained decision margin. A margin is the frozen span minus the current runner, under both sum and mean. The magnitude stays `0.01`.

The step is restored unless every existing check passes, including the carried reading, the retained readings, a shared new both-hit, the untrained copy, and the reload. `phase 2 closed true` is allowed only in a log that meets the checks. This lock is not that log.

```text
maslow.exe curb
```
