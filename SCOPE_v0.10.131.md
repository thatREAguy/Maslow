# Maslow v0.10.131 — Lexical spread

**Status:** implemented. Not yet run on the training machine. Not installed. Step 4 stays open. The parameter count stays 70,235. No parameter was added. No negation rule was added. This is not a 99.4% result. This is not autonomous learning.

The slot loss and the byte decoder stay. Two lessons are trained from the same locked file for 200 steps. Each lesson is shown 800 affirmative rows and 800 negative rows. Three seeds change the order of a lesson. They are not three initializations.

| Arm | Lesson | Entities | Contexts | Outcomes | Rows |
|---|---|---|---|---|---|
| A | existing | 14 | 6 | 8 | 1,344 |
| B | diverse | 84 | 42 | 8 | 1,344 |

The diverse lesson is matched pairs. A pair changes only `is` and `is not`. Each diverse entity is in 16 rows. Each diverse context is in 32 rows. The outcome words are the same eight colors.

The gate is a new sealed set of 32 pairs, 64 sentences. It does not reuse the inspected v0.10.128 holdout, the 64-sentence suite, or the original eight. The original eight are reported and are not the gate. A false affirmation is a negative sentence read as `is`. An abstention is an empty relation. A pair counts only when both members are exact. Nothing is installed unless every seed of one arm is exact on both readings and the contradiction test then passes.
