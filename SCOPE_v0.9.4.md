# Maslow v0.9.4 — Compositional semantic learning

**Status:** locked. Command: `maslow.exe compose`. Reload: `maslow.exe compose load`.

**Starts after:** v0.9.3 at `bc520a3`. That run stays a valid result. Unseen wording of a known cell reached 79/120 on the selected seed. The two held-out cells reached 0/24. The reload stored 10 facts and answered them with no weights. It did not parse those sentences.

## What this experiment asks

Can the same 69,915-parameter compiler read the fields that are written in a sentence, including a color that is not the stored fact? A separate Rust check decides what is stored. The weights are not the fact table.

## Labels

The target record follows the words, not the truth table.

| Sentence | Target | Stored? |
|---|---|---|
| `day sky is blue` | assert sky, clear day, blue | Yes, if that cell is a training fact and the parse is exact |
| `day sky is green` | assert sky, clear day, green | No. A wrong color is a parse, not a reject |
| `day sky color?` | query sky, clear day, no value | The printed color comes from the fact table, not from the value head |
| `day sky is not green` | negate sky, clear day, green | No |
| `day coal is black`, sunset, or a sentence with no entity | reject | No |

Coal, sunset, and a missing entity stay rejects. A familiar entity with an unfamiliar or false color does not.

## Data

Same closed labels. No new head row. Twelve cells in the truth table. Two cells never appear as a true fact in train or validation, and they are never stored.

Training must not let the model guess the color from the entity and the context. Every training cell has sentences that state its true color and sentences that state a different color. Every training entity, context, and value appears with more than one partner.

| Split | Role | Selection |
|---|---|---|
| Train | 1,000 sentences | Used to fit |
| Validation | Balanced, disjoint templates, true and false asserts, queries, negates, rejects | The only split used to pick a checkpoint or a seed |
| Familiar combination | Training templates on the two held-out cells | Scored after selection |
| Unfamiliar wording | Unseen templates on training cells | Scored after selection |
| Both | Unseen templates on the held-out cells | Scored after selection |

At least 40 templates. A test template is not a training template. The familiar-combination sentences are new because the cell is new, even though the template was trained.

## Training

Same learning rate `1e-3`, batch of 8, and four seeds as v0.9.3. Step cap 2,000. Validation complete-record accuracy is checked every step. Patience 200 after the first improvement. Restore that checkpoint. Training fit is checked every 20 steps and that snapshot is scored too.

The seed whose restored checkpoint has the highest validation complete-record accuracy is the one that writes the structure file. A tie goes to the lower seed. The three test splits are not an input to that choice.

## What is reported

On both snapshots, for all three test splits: complete-record accuracy and the accuracy of operation, entity, context, and value. Relation accuracy is not evidence.

Also: false stores (a stored cell that is not a true training fact, or a reject stored as a color), and how often a false assert was parsed correctly but not stored.

The query answer shown to the user comes from the fact table after a correct parse. It is not the value head.

`maslow.exe compose load` is a second process. It reads the structure file only, opens no safetensors, and spends 0 forwards and 0 credits. It looks up a stored key. It does not interpret a new sentence. The report says that.

The command passes when those measurements were taken under these rules. A high score is not a promotion.

## Files

`maslow.exe compose` writes `maslow_v094_experience.json`, `maslow_v094_structures.json`, `maslow_v094_load.json`, and `maslow_v094_<seed>_<val|train>.safetensors`.

Does not write `maslow_v091_*`, `maslow_v092_*`, `maslow_v093_*`, `maslow_language.safetensors`, `maslow_experience.json`, or `maslow_structures.json`.

## Out of scope

- More parameters or a new head row
- Using a test split to choose a seed or a checkpoint
- Labeling a false color as reject
- Treating the reload as a parser
- Open-domain text
- A 99.4% claim
