# Maslow v0.9.4.3 — Pointer loss

**Status:** locked. Command: `maslow.exe pointers`. Reload: `maslow.exe pointers load`.

**Starts after:** v0.9.4.2. That run stays valid. Five role queries beat the shared final position on one-field pairs. The context register still peaked inside the color word. Nothing in the classification loss required a register to look at its own word.

## What this experiment asks

If the attention itself is trained to land on the word, does the head stop reading the mixture at the end of the sentence? The backbone, the heads, the five queries, the corpus, the seeds, and the learning rate stay the ones from v0.9.4.2. No new parameters. The parameter count stays 70235.

During training, three extra terms are added to the loss. The entity register's attention mass must fall inside the entity word. The context register's mass must fall inside the context word. The value register's mass must fall inside the written color. Queries have no color word, so their value pointer is not trained. Operation and relation are not given a pointer target. The five classification losses stay.

Validation on the two unseen cells is still the only way to choose a checkpoint or a seed. A pointer hit is not a selection score.

## What is reported

The same three test splits, the same one-field pairs, and the same Rust parser ceiling.

On the familiar held-out asserts: how often each of those three registers lands inside its word, and how often the value register still lands on the last token. For one sentence of each pair, the token index and the character there. The count of familiar sky read as grass.

The reload looks up a stored key and does not interpret a sentence. A higher score than v0.9.4.2 is not a promotion.

## Files

`maslow.exe pointers` writes `maslow_v0943_experience.json`, `maslow_v0943_structures.json`, `maslow_v0943_load.json`, and `maslow_v0943_<seed>_<val|train>.safetensors`.

Does not write `maslow_v0942_*`, `maslow_v0941_*`, `maslow_v094_*`, `maslow_language.safetensors`, `maslow_experience.json`, or `maslow_structures.json`.

## Out of scope

- A larger backbone or a second block
- Reading the raw token instead of the contextual state
- New sentences or a new ontology
- Using a test split, a pair score, or a pointer hit to choose a seed
- Treating the reload as a parser
- A 99.4% claim
