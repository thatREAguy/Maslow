# Maslow v0.6 — Persistent Learning Cycles

**Starts after:** `v0.5.5` at `d5e012a`

## Command
`maslow.exe resume`

`save` still starts from new weights. `resume` does not.

## Cycle
1. Load experience, then the checkpoint. The ids must match.
2. Decide from the latest attempt of the same strategy on the same corpus.
3. Measure validation before training.
4. Train only if authorized.
5. Measure validation after training.
6. Replace the checkpoint only when validation improved. Otherwise restore the pre-cycle weights and keep the file.
7. Record the attempt, including a failure, and the steps it spent.

## Validation
Five held-out sentences, scored in one forward pass each. They are not copies of the training corpus.

## Success
Validation loss fell or validation accuracy rose. A lower training loss alone is not success.
