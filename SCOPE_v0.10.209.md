# Maslow v0.10.209 — Absent

**Status:** locked. Not yet run. This command does not train. It does not add a class. It does not write a checkpoint. The seated file is not rewritten. The locked checkpoint is not overwritten. The pick files are not rewritten. No copy is installed. This is not a 99.4% result. This is not autonomous learning.

The learned slot stays the absence mechanism. No equivalence table is applied. No programmed blank is applied. Canonical `day` and `clouds` are not this command.

Seed 211 at step 2000 was trained with `loss_sign`. That loss does three different things with an empty context.

`pointer_nll` skips a context span whose end is not past its start. An empty context is not a target there, and that forward has no slot.

`loss_sign` then trains role 3 onto the learned slot when the context is empty. The weight on that term is 2.

The presence head is trained on the same rows. `point_none` does not read it. A word is selected only when its score strictly beats the slot. The mean divides the word by its length. The slot score is not divided.

The command prints, for each of the seventy sentences, whether the slot index is inside the context row, the slot score, the best context word under the mean and under the sum, the entity's own role-1 score, the context-row score on that entity, and the context-row score on the gold context when that word exists. The class is one of five. True absence: the gold context is empty and the slot wins. Failed abstain: the gold context is empty and a word wins. Extracted: the gold context is the chosen word. Missed word: some other word wins. False absence: the gold context is a word and the slot wins.

One bare row, `bracken is blue`, is run backward and not stepped. The command reports whether that loss puts a gradient on `none` and on `presence.weight`. The weights are not saved.

Nothing below is a score until the training machine runs it.

```text
maslow.exe absent
```
