# Maslow v0.9.4.8 — Operation cue, fresh reserve, word cache

**Status:** locked. Command: `maslow.exe operation`. Reload: `maslow.exe operation load`.

**Leading architecture:** v0.9.4.7 at pointer weight 0.50. This run does not replace it and does not write `maslow_v0947_*`.

## Recorded baselines, not rerun

| Reader | What it still holds |
|---|---|
| No pointer, v0.9.4.2 | Unfamiliar wording 182/384. Pairs 108/144. |
| Pointer weight 0.25 | Pairs 115/144. |
| Contextual registers, λ = 0.50 | Validation 187/195 before the local pass. |
| v0.9.4.7 local, λ = 0.50 | Unfamiliar wording 166/384. Operation 209/384. Value 308/384. Pairs 107/144. Both-unfamiliar operation 51/96. |

## Three measurements

1. Operation reads one word at a time, like entity, context, and value. The pointer also covers the literal cue in the template (`is`, `not`, `color?`, and the rest) at weight 0.50. A template with no literal cue gets no operation pointer. Relation stays contextual because its label is constant. No new parameters. The count stays 70235.

2. A fresh split is reserved before this run is scored. The cells are `grass|sunset` and `coal|night`. The templates are `state`, `stated`, `probe`, `nix`, and `nixes`. They are not in training, validation, familiar wording, unfamiliar wording, or the both-unfamiliar split. Validation cells still choose the seed. The fresh split does not.

3. At evaluation, under the frozen checkpoint, a word's local state is computed once and reused. Training does not use the cache. The cached reading must match the uncached reading. The report counts cold and warm block applications.

## What would answer the questions

- Unfamiliar-wording operation moving up from 209/384 without the fresh split being used to get there.
- The fresh operation count, reported and not used for selection.
- A warm cache that matches the uncached reading and applies the local block fewer times.

A higher score than v0.9.4.7 is not a promotion.

## Files

`maslow.exe operation` writes `maslow_v0948_experience.json`, `maslow_v0948_structures.json`, `maslow_v0948_load.json`, and `maslow_v0948_<seed>_<val|train>.safetensors`.

## Out of scope

- Replacing v0.9.4.7
- Rerunning λ = 0 or λ = 0.25
- Putting the compiler on the request path
- Using the fresh split, the wording score, or the pair score to choose the seed
- New parameters
- A 99.4% claim
