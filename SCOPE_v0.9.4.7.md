# Maslow v0.9.4.7 — One word at a time

**Status:** locked. Command: `maslow.exe local`. Reload: `maslow.exe local load`.

**Starts after:** v0.9.4.6. Contextual registers at pointer weight 0.50 stay the baseline. Token-embedding registers stay a negative result.

## What this experiment asks

The query still finds the word from the full contextual states. Entity, context, and value no longer read those states. They read a second pass of the same block over one whitespace-delimited word. Positions inside that word count from its first letter, so `sky` is the same sequence after `night` and after `day`. The register is the mixture of those word-final states, weighted by how much attention landed inside each word.

Operation and relation stay on the full contextual register. Relation is a constant label. Several templates have no operation word.

Whitespace is read from the bytes. It is not the answer key. The pointer still has to choose the word. Pointer weight stays 0.50. No new parameters. The count stays 70235. One optimizer step applies the block twice.

The two validation cells choose the checkpoint and the seed. They do not choose the representation.

## What would answer the question

On the validation checkpoint, value staying near the v0.9.4.4 count of 266/384 on unfamiliar wording, while the one-field pairs move up from 64/144.

A higher score than v0.9.4.4 is not a promotion. If value collapses, the baseline stays v0.9.4.4.

## Files

`maslow.exe local` writes `maslow_v0947_experience.json`, `maslow_v0947_structures.json`, `maslow_v0947_load.json`, and `maslow_v0947_<seed>_<val|train>.safetensors`.

Does not write `maslow_v0946_*`, `maslow_v0945_*`, `maslow_v0944_*`, `maslow_v0943_*`, `maslow_v0942_*`, `maslow_v0941_*`, `maslow_language.safetensors`, `maslow_experience.json`, or `maslow_structures.json`.

## Out of scope

- New parameters or a larger block
- Another pointer-weight sweep
- Putting operation on the local pass
- New sentences or a new cell split
- Routing ordinary requests through the compiler
- Using a test field to choose the seed
- A 99.4% claim
