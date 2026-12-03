# Maslow v0.10.30 — Semantic baseline

**Status:** control reproduced. The progression is not implemented. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. No candidate is promoted. This is not a 99.4% result.

**Starts after:** the field-score reproduction on the training machine, pull `5520abb..4464e28`. The printed score matched the table below, including refused 14 and missing 24. The command stopped at `the fieldscore read did not hold`. That refusal is the control.

The field scores are a failure of exposure, not a verdict on the structural system. The reader was asked to reconstruct wording it had not been trained on. Six of the twenty paraphrases are cut at 32 bytes before inference. The training list is 36 short sentences. This lock does not add vocabulary, widen the window, or add parameters.

## Baseline to preserve

Command: `maslow.exe fieldscore`. Seed `91028`. Admit at 0.90. The operation peak is included. The answer key is not used for admission.

| Check | Result |
|---|---|
| Structural | 60/60 |
| Entity | 19/20 |
| Context | 9/20 |
| Relation | 6/20 |
| Outcome | 10/20 |
| Exact paraphrase | 1/20 |
| Withheld | 17 |
| False admissions | 3 |
| Loads / unloads / forwards | 20 / 20 / 40 |

The exact reading was withheld at confidence 0.728. The three admissions were wrong, and each was a context miss. The command did not pass. The structural ledger, the gate, and the leading checkpoint were not replaced.

## Next candidates

One variable at a time. The structural system stays. The same 100 inputs, the same seed, and the same 0.90 rule are the comparison. A candidate is not promoted by a higher count.

| Candidate | The only change | Held fixed |
|---|---|---|
| A | None. This is the measured reader. | 70,235 parameters, 32-byte window, 36 training sentences |
| B | More linguistic exposure on the same architecture | 70,235 parameters, 32-byte window, structural system |
| C | A longer context window | The exposure chosen in B, the parameter count, the structural system |
| D | More selective neural capacity | The exposure and the window chosen before it, the structural system |

A is already measured. B is the next experiment. C and D do not start until B has been scored on this same table. The objective is the smallest exposure and capacity that reconstructs the fields reliably. A smaller model is not the goal if it cannot do that.

A count is not a promotion. A document hash is still not an independent witness.

## Finding

A recognized question with no stored fact and a recognized question blocked by evidence take the same path in `fieldscore`. `session.ask` returns both as a structural result. The loop then continues. The reader is not opened.

On the locked 100 inputs that split is 22 answered, 14 refused, and 24 missing. The 24 missing inputs are grammatically recognized and have no fact. The 14 refused inputs are recognized and the evidence blocks an answer. Neither reaches the reader. The 20 paraphrases are not in that split: `ask` returns nothing for them, and they are the inputs the reader scored at 1/20. This finding does not explain that score.

The field-score command is unchanged. A missing answer is still not a neural reading, and it is still not a stored fact. Absence of knowledge is not yet treated as a chance to investigate.

## Progression

The control stays candidate A. The next change is linguistic exposure only. The context window and the parameter count stay at 32 bytes and 70,235 until that exposure has been scored on this same table. Selective capacity is not increased unless that score shows the exposure and the window were not enough. None of those candidates has a command yet.

The missing-knowledge path stays out of that progression. It is an architectural limit, not a training variable. A later cycle may let a recognized gap ask whether it can be investigated, and whether a result should be kept. That cycle does not change this control, and it does not promote a reader.

The suites for that progression are `exposure`, `window`, and `capacity`. They are described in `SCOPE_v0.10.31.md`. They have not been scored. This control is unchanged.


