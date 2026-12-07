# Maslow v0.10.148 — Three arms

**Status:** ran on the training machine. The protocol held, including reload. Nothing was installed. The count stayed 70,235. Phase 1 is not this command. The earlier `eight` row stays 3 of 8 and 3 of 8. Step 4 stays open. This is not a 99.4% result. This is not autonomous learning.

The parameter count stays 70,235. Both poolings are scored. The bare eight are one set. The holdout is another. The holdout is not the lesson.

| Arm | What it does |
|---|---|
| A | The absent-context decoder. Zero extra steps. The seated file |
| B | 200 steps on the four place pairs. Only the context query is written. The backbone is detached. The other role rows are checked |
| C | 200 steps of the slot loss on those pairs mixed into the diverse lesson |

A relation match is counted against arm A. It is not a full-field match. None of these files is seated.

## What the training machine printed

Arm A is the seated file with the absent-context decoder and no extra steps. Arm B wrote only the context query. Its relation matched arm A on 16 of 16 and 16 of 16. Arm C did not. Its relation matched arm A on 12 of 16 and 12 of 16.

| Arm | Bare mean | Bare sum | Holdout mean | Holdout sum | Relation vs A |
|---|---|---|---|---|---|
| A | 5 of 8 | 4 of 8 | 6 of 8 | 5 of 8 | 16 of 16 and 16 of 16 |
| B | 5 of 8 | 5 of 8 | 6 of 8 | 6 of 8 | 16 of 16 and 16 of 16 |
| C | 4 of 8 | 4 of 8 | 5 of 8 | 6 of 8 | 12 of 16 and 12 of 16 |

Arm B changed two sum fields and no relations. `chert is gray` and `tahr is gray` became exact on the sum. `silt`, `basalt`, `lichen`, `zebu`, and `oryx` still fill the context slot when the sentence has no place. Arm C made `silt`, `zebu`, and `oryx` exact, and it emptied the relation on `mica` and `mink`. `thorn is not blue at noon` came back `thorn|noon|is|blue`. `lichen` put `not` in the outcome slot. Phase 1 was not closed.

```text
maslow.exe arms
```
