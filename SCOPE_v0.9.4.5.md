# Maslow v0.9.4.5 — Word registers

**Status:** locked. Command: `maslow.exe words`. Reload: `maslow.exe words load`.

**Starts after:** v0.9.4.4. That run stays valid. Validation chose pointer weight 0.50. That arm put the registers on the words and made the pairs worse. No weight kept both the validation gain and the unfamiliar wording.

## What this experiment asks

The query still looks at the contextual states to find the word. The register no longer stores those states. It stores the token embedding at the attended positions. The vector for `sky` no longer contains `night` or `day`.

Pointer weight stays 0.50. The backbone, the heads, the five queries, the seeds, the sentences, and the optimizer stay the same. No new parameters. The count stays 70235.

The two validation cells choose the checkpoint and the seed. They do not choose the architecture. Attention mass inside a word is reported and does not vote. Operation is still not given a pointer. Several templates have no operation word.

## What is reported

The same three test splits, the same one-field pairs, the Rust parser ceiling, and operation accuracy on unfamiliar wording.

On the familiar held-out asserts: how often each register lands inside its word, and the share of attention mass inside the entity word, the context word, and the color word.

The reload looks up a stored key and does not interpret a sentence. A higher score than v0.9.4.4 is not a promotion.

## Files

`maslow.exe words` writes `maslow_v0945_experience.json`, `maslow_v0945_structures.json`, `maslow_v0945_load.json`, and `maslow_v0945_<seed>_<val|train>.safetensors`.

Does not write `maslow_v0944_*`, `maslow_v0943_*`, `maslow_v0942_*`, `maslow_v0941_*`, `maslow_language.safetensors`, `maslow_experience.json`, or `maslow_structures.json`.

## Out of scope

- Another pointer-weight sweep
- A larger backbone
- Pointing the operation head
- New sentences or a new cell split
- Using wording, pairs, or attention mass to choose a seed
- A 99.4% claim
