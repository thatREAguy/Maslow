# Maslow v0.9.4.2 — Role registers

**Status:** locked. Command: `maslow.exe roles`. Reload: `maslow.exe roles load`.

**Starts after:** v0.9.4.1 at `4df5453`. That run stays valid. The parser scored every generated sentence. The network did not. One-field pairs were almost never both correct. The five heads were reading one shared final position.

## What this experiment asks

If each field has its own register, does a one-field change leave the other fields still? The backbone, the heads, the corpus, the seeds, and the learning rate stay the ones from v0.9.4.1. The only addition is five learned queries, 320 parameters. Each query takes its own weighted sum of the token states. The head reads that sum. It does not read the last position.

## What is reported

The same three test splits, the same one-field pairs, and the same Rust parser ceiling.

Also, on the familiar held-out asserts: how often the value register lands inside the color word, the entity register inside the entity word, and the context register inside the context word. The same count includes how often the value register still lands on the last token. For one sentence of each pair, the report also prints the token index and the character there.

Validation on the two unseen cells is still the only way to choose a checkpoint or a seed. Optimizer forwards and validation forwards stay separate.

The reload looks up a stored key and does not interpret a sentence. A higher score than v0.9.4.1 is not a promotion.

## Files

`maslow.exe roles` writes `maslow_v0942_experience.json`, `maslow_v0942_structures.json`, `maslow_v0942_load.json`, and `maslow_v0942_<seed>_<val|train>.safetensors`.

Does not write `maslow_v0941_*`, `maslow_v094_*`, `maslow_language.safetensors`, `maslow_experience.json`, or `maslow_structures.json`.

## Out of scope

- A larger backbone or a second block
- Five copies of the transformer
- Changing the training sentences
- Using a test split or a pair score to choose a seed
- Treating the reload as a parser
- A 99.4% claim
