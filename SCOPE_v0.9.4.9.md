# Maslow v0.9.4.9 — Seeded reading, neural only on a refusal

**Status:** locked. Commands: `maslow.exe request`, `maslow.exe request load`, `maslow.exe compile "..."`, `maslow.exe recall <structures.json> "..."`.

**Leading reader:** v0.9.4.7 at pointer weight 0.50. This command does not train, does not write `maslow_v0947_*` or `maslow_v0948_*`, and does not replace that reader.

## What this is

The operation-cue run removed the words that distinguish `is`, `is not`, and `is ... known`. The seeded grammar already separates those sentences. Using that grammar as the answer for a sentence it recognizes is the cheap rung. It is not a neural result.

| Sentence | Who answers | What is reported |
|---|---|---|
| A sentence the grammar recognizes | The seeded binder. No weights. | `seeded` |
| A sentence the grammar refuses | The frozen v0.9.4.7 local checkpoint, one forward, word cache on | `neural` |
| A refusal when that checkpoint is absent | Nothing is invented | `unanswered` |

A query value comes from `facts` in `maslow_v0947_structures.json`. The `allowed` map is the seeded answer key and is not read. A missing key is a miss. An assertion is kept only when its color is already the stored fact. It does not add a fact. A negation does not write. The value head never answers.

`request load` is a second process. It answers the stored readings and does not parse a sentence. A wording that was not in the first process is a miss.

## Out of scope

- Treating a seeded parse as compiler accuracy
- Operation-local weights
- New parameters
- A 99.4% claim
