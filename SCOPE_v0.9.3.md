# Maslow v0.9.3 — Semantic generalization

**Status:** locked. Command: `maslow.exe generalize`. Reload: `maslow.exe generalize load`.

**Starts after:** the v0.9.2 convergence result and a green `attempt_reloads_the_registered_checkpoint`. v0.9.2 stays a valid result. The typed arm fit 35/35 on four seeds in fewer optimizer steps than the byte arm. That is a step count, not a measured cut in total compute, and it is not a promotion.

## What this experiment asks

Can the existing 69,915-parameter typed compiler turn unfamiliar wording into the right record, and can a second process answer from the stored records with the weights unloaded?

It does not ask for a larger model. The heads stay as they are, so the world stays inside the current labels: sky, grass, snow, sun; clear day, night, overcast; the existing color values; assert, query, and negate. Coal and sunset stay unsupported. Relation is still `typical_color` on every legal fact, so relation accuracy is not evidence.

## Data

A seeded generator writes original sentences. No downloaded corpus. The generator is not allowed to multiply one template by a handful of synonyms and call that a new sentence.

| Split | Role | Rule |
|---|---|---|
| Train | 1,000 sentences | Several surface forms of the training facts, including assert, query, and negate |
| Validation | Balanced, and disjoint from train | Different wording of those same facts. Used only to choose the checkpoint. Every training entity, context, value, and operation appears here |
| Wording test | Unseen templates | Same facts, templates that were not in train or validation |
| Combination test | Unseen cells | At least two `(entity, context)` facts that never appear in train. Score the parse. Do not store them |
| Reject | Unsupported or ambiguous | Coal, sunset, a contradiction of a training fact, and a sentence with no entity |

At least 40 distinct templates. A template used in train cannot be the wording-test template for the same fact.

## Training

Same typed model, same learning rate `1e-3`, same batch of 8, same four seeds as v0.9.2. No byte arm. No new parameters.

Step cap 2,000. That is about ten passes over 1,000 sentences. Checkpoint selection is validation complete-record accuracy, checked every step, not loss on two clear-day queries. Patience 200 after the first improvement. Restore that checkpoint before scoring. Training-fit is checked every 20 steps, and that best snapshot is kept and scored, so an overfit gap is visible. Do not early-stop on the v0.9.1 validation pair.

## What is reported

On both snapshots, for the wording test and the combination test:

- Complete-record accuracy
- Accuracy of operation, entity, context, and value
- False accepts: a stored fact whose `(entity, context)` was not a training cell, or a reject probe stored as a color fact

Then a second process runs `maslow.exe generalize load`. It may read the structure file only. It must not open a safetensors file. Forwards and gate credits are 0. Wording-test questions whose facts were stored must answer. Combination cells and reject probes must not come back as stored colors.

The command passes when those measurements were taken under the rules above. A high held-out score is not required for the protocol to pass, and it is not a promotion.

## Files

`maslow.exe generalize` writes `maslow_v093_experience.json`, `maslow_v093_structures.json`, `maslow_v093_load.json`, and `maslow_v093_<seed>_<val|train>.safetensors`.

`maslow.exe generalize load` reads the structure file in a new process.

Does not write `maslow_v091_*`, `maslow_v092_*`, `maslow_language.safetensors`, `maslow_experience.json`, or `maslow_structures.json`.

## Out of scope

- More parameters, another block, or a new head row
- Open-domain text, or an answer to "why is the sky blue"
- Treating relation accuracy as learning
- A byte-arm rematch
- Calling the optimizer-step gap from v0.9.2 a compute reduction
