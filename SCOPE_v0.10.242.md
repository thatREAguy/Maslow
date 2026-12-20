# Maslow v0.10.242 — Joint displacement

**Status:** locked. This is not a run. Nothing is trained. Nothing is written by this lock. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

The checks in `SCOPE_v0.10.221.md` are not changed. No parameter is added. `loss_sign` is not changed. Gold is not an argument. The magnitude stays `0.01`.

The source of `curb` was inspected before this lock.

`apply_named_step` writes `θ - lr * slope`. There is no clip, no Adam step, and no per-parameter rescaling after that multiply. A constant `lr` does not by itself reverse a half-space. That suspected transform is not in the `curb` path.

The defect that is in the source is the loop. `project_against` runs once per retained margin, in order. A later projection can put an earlier dot product back on the harmful side. `curb` never checked the earlier margins again. Fired 5 of 8 is not a joint constraint.

`delta` builds the displacement first: `-lr` times the `loss_sign` gradient. It then projects that displacement onto all retained half-spaces together. The stored change is that vector. Nothing scales it afterward. If the joint system is not feasible, the step is not applied.

A margin half-space is linear. A finite step can still move a readout. The original gate still requires one shared new both-hit, both seeds, both poolings, no regression, and a reload. That gate is not relaxed.

Retention is not the evaluation set and not the outside evidence. Each of the four kinds must freeze four readings whose entities differ. One sentence form per entity and preposition is kept, so the fill cannot stop at `agar` and `aloe`. The frozen tuple is still the reader's own agreed read.

```text
maslow.exe delta
```
