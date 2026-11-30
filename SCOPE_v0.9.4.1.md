# Maslow v0.9.4.1 — Field independence

**Status:** locked. Command: `maslow.exe fields`. Reload: `maslow.exe fields load`.

**Starts after:** v0.9.4 at `be9a1f1`. That run stays valid. On the selected checkpoint, unfamiliar wording of a known cell was 82/160. Familiar wording of a held-out cell was 12/200. Both together were 1/32. False colors on known cells were parsed and not stored. The held-out cell was not.

## What this experiment asks

Can the same 69,915-parameter compiler read one field when that field is the only thing that changed? Each training cell states every color, not one true color and one alternate. A Rust template parser is the ceiling for this grammar. It is not a replacement.

## Data

Eight training cells. Two other cells are validation and never appear in training. `sky|night` and `grass|overcast` are the test cells and never appear in training or validation.

Asserts, queries, and negates are equal in count. Every training cell states all eight colors. A wrong color is still an assert. Coal, sunset, and a sentence with no entity stay rejects.

| Split | What it is | Used to select? |
|---|---|---|
| Train | 768 sentences, balanced operations, all eight colors | Fit only |
| Validation | The same templates on the two validation cells | Yes. The only selection split |
| Familiar test | The same templates on the two test cells | No |
| Wording test | New templates on the training cells | No |
| Both | New templates on the two test cells | No |
| Pairs | Two sentences that differ in one field | No |

## Training

Same learning rate `1e-3`, batch of 8, and four seeds. Step cap 2,000. Patience 200 on validation complete-record accuracy after the first improvement. The lower seed wins a tie. Training fit is checked every 20 steps.

Optimizer forwards, training-fit forwards, and validation forwards are counted separately.

## What is reported

On both checkpoints, for the three test splits: complete-record accuracy, field accuracy, and the off-diagonal confusions for operation, entity, context, and value.

On the one-field pairs: how often both sentences are right, and how often the two predictions differ in only the field that changed.

The Rust parser's score on the same three splits. It knows the templates and the word lists. It does not know which color is true.

False stores stay a true training color only. The reload looks up a stored key and does not interpret a sentence.

The command passes when those measurements were taken. A higher score than v0.9.4 is not a promotion.

## Files

`maslow.exe fields` writes `maslow_v0941_experience.json`, `maslow_v0941_structures.json`, `maslow_v0941_load.json`, and `maslow_v0941_<seed>_<val|train>.safetensors`.

Does not write `maslow_v093_*`, `maslow_v094_*`, `maslow_language.safetensors`, `maslow_experience.json`, or `maslow_structures.json`.

## Out of scope

- More parameters, another block, or a separate attention pool per field
- Using a test split or a pair score to choose a seed
- Treating the Rust parser as the compiler
- Treating the reload as a parser
- A 99.4% claim
