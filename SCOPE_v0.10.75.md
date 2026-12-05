# Maslow v0.10.75 — Pointer constraints

**Status:** implemented. The training machine has not pasted this run. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. Nothing is promoted. This is not a 99.4% result. This is not autonomous learning.

`bound` keeps the twelve clear sentences and the 48-step word pool. The command is not `roles` and it is not `assign`. Three seeds only shuffle the lesson. No parameter is added. The leading checkpoint is not written.

The changes are trained separately before they are combined.

| Arm | What changes | What stays |
|---|---|---|
| Control | Nothing | The v0.10.74 pool, 48 updates |
| Mask | Content pointers cannot land on `at`, `is`, or `not` | The same lesson and the operation pointer |
| Exclusive | The three content pointers cannot select the same word | The same lesson, with function words still available |
| Relocated | The lesson moves the outcome off the last word in half of its sentences | The unconstrained pointer |
| Combined | Mask, exclusivity, and the relocated lesson | The parameter count |

The mask and the exclusivity rule are constraints on the existing pointers. They do not encode a grammar. Each arm prints its update count and its wall-clock time, because a constraint can add work inside an update. Seed 7 prints every clear-sentence miss with the chosen words and the attention mass on those words. The other seeds print the counts.

An arm beats the control only when its full-sentence count on the twelve is higher on that seed. The anchor rule still scores full 12/12, and beating it is a separate line. The six outcome-first sentences are scored and they are not the line.

A rejected proposal is not a target. The score does not admit a fact. Two external documents still make `n9001 is hot at dawn` consistent without the reader.
