# Maslow v0.9.4.4 — Pointer weight

**Status:** locked. Command: `maslow.exe lambda`. Reload: `maslow.exe lambda load`.

**Starts after:** v0.9.4.3. That run stays valid. Pointer weight 1 reached 179/195 on the validation cells and put the registers on the words. Unfamiliar-wording operation accuracy fell from 216/384 (56.3%) to 196/384 (51.0%).

## What this experiment asks

Can a smaller pointer weight keep the validation gain without that loss? The loss is classification plus lambda times the pointer term. Four arms, same architecture, same seeds, same sentences, same optimizer:

| Arm | Lambda |
|---|---:|
| Role registers, no pointer term | 0 |
| Light | 0.25 |
| Moderate | 0.50 |
| Current pointer run | 1 |

No new parameters. The count stays 70235. The register is still a weighted sum of contextual states.

The two validation cells choose the checkpoint, the seed, and the lambda. A tie goes to the smaller lambda. Familiar wording, unfamiliar wording, both, pairs, and operation accuracy are the final comparison. They do not vote. The dataset is unchanged, so this is not a new split. It is the existing held-out split, used only after the weight is chosen.

## What is reported

For every arm: validation complete-record accuracy, the held-out splits, operation accuracy on unfamiliar wording, the one-field pairs, and whether the registers landed on their words.

The reload looks up a stored key for the chosen arm and does not interpret a sentence. A higher score than v0.9.4.3 is not a promotion.

## Files

`maslow.exe lambda` writes `maslow_v0944_experience.json`, `maslow_v0944_structures.json`, `maslow_v0944_load.json`, and `maslow_v0944_l000|l025|l050|l100_<seed>_<val|train>.safetensors`.

Does not write `maslow_v0943_*`, `maslow_v0942_*`, `maslow_v0941_*`, `maslow_language.safetensors`, `maslow_experience.json`, or `maslow_structures.json`.

## Out of scope

- Reading the token embedding instead of the contextual state
- A larger backbone
- New sentences or a new cell split
- Using wording, pairs, or operation accuracy to choose lambda
- A 99.4% claim
