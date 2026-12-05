# Maslow v0.10.76 — Constrained binding

**Status:** implemented. The training machine has not pasted this run. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. Nothing is promoted. This is not a 99.4% result. This is not autonomous learning.

`bind` keeps the twelve clear sentences. The mask from v0.10.75 is the candidate to beat. Three seeds only shuffle the lesson. No parameter is added. The leading checkpoint is not written. Each training uses 48 updates, and the wall-clock time is printed once per weight file. Greedy, joint, and abstention reuse the masked weights, so they do not add a training pass.

| View | Weights | Readout |
|---|---|---|
| Pool | Unmasked lesson | Unmasked, independent |
| Mask-read | Unmasked lesson | Function words removed only at the read |
| Mask-train | Masked lesson | Function words allowed at the read |
| Mask-both | Masked lesson | Function words removed at the read |
| Greedy | Masked lesson | Highest mass first, then the next free span |
| Joint | Masked lesson | The distinct spans with the greatest total mass |
| Abstain | Masked lesson | Holds a role below mass 0.50, within 0.15 of the next span, or on a repeated span |
| Mixed | Masked lesson, half familiar and half relocated, assertions equal negations | Same mask as mask-both |

The two assignment rules are not a grammar. A tie keeps the earlier span. An abstention is a refusal, not a correct field and not a wrong field. Those two cutoffs were fixed before the run.

Six sentences use an order that is not in either lesson and that contains no `at`. The anchor rule scores full 0/6 on them. They are not part of the twelve-sentence line. The six outcome-first sentences are scored separately. A view beats mask-both only when it finishes more of the twelve on that seed.

A rejected proposal is not a target. The score does not admit a fact. Two external documents still make `n9001 is hot at dawn` consistent without the reader.
