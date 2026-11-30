# Maslow v0.9.4.6 — Entity word register

**Status:** locked. Command: `maslow.exe entity`. Reload: `maslow.exe entity load`.

**Starts after:** v0.9.4.5. That run stays a negative result. v0.9.4.4 at pointer weight 0.50 stays the stronger measured architecture.

## What this experiment asks

Only the entity register changes. It reads the token embedding at the positions the query found. Operation, relation, context, and value keep reading the contextual state.

Relation is not a measured change. Its label is constant. The relation head stays on the contextual state so the constant is not treated as a result.

Pointer weight stays 0.50. The pointer still covers the entity word, the context word, and the color word. The backbone, the heads, the five queries, the seeds, the sentences, and the optimizer stay the same. No new parameters. The count stays 70235.

The two validation cells choose the checkpoint and the seed. They do not choose the representation. Unfamiliar-wording entity accuracy does not vote.

## What would answer the question

On the validation checkpoint, unfamiliar-wording entity staying near the v0.9.4.5 count while operation, context, and value move back toward the v0.9.4.4 counts.

A higher complete-record score than v0.9.4.4 is not required, and it is not a promotion. Ordered word spans are not in this run.

## Files

`maslow.exe entity` writes `maslow_v0946_experience.json`, `maslow_v0946_structures.json`, `maslow_v0946_load.json`, and `maslow_v0946_<seed>_<val|train>.safetensors`.

Does not write `maslow_v0945_*`, `maslow_v0944_*`, `maslow_v0943_*`, `maslow_v0942_*`, `maslow_v0941_*`, `maslow_language.safetensors`, `maslow_experience.json`, or `maslow_structures.json`.

## Out of scope

- Putting context or value back on the token embedding
- An ordered span encoder
- Another pointer-weight sweep
- A larger backbone
- New sentences or a new cell split
- Using a test field to choose the seed
- A 99.4% claim
