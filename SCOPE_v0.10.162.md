# Maslow v0.10.162 — Decoder-aligned rank

**Status:** built. Not run. The installed file is not trained. Nothing is installed. The count stays 70,235. The decoder is not changed. Phase 1 is not this command. Step 4 stays open. This is not a 99.4% result. This is not autonomous learning.

The control and the align copy use the `margin` lesson, the same 200 steps, and the same full block. Embeddings stay frozen. The other role rows stay frozen. The context row is written. The only change is the rank term.

The existing rank pushes a word's mean logit below `-1` on an unplaced negative, and it skips a word after `at`. It does not score a placed row. The decoder does not do that. `pick_context` reads the softmax that includes the absent class. The raw-sum winner is divided by its length. The mean winner is already a mean. Absent wins only when it is strictly above that comparable score. The aligned rank trains both of those decisions, on an empty context and on a present context. Acceptance is still the decoder. This command does not relax it.

Eight fresh sentences are scored and are not in the lesson: `tenrec is pale`, `tenrec is pale at sike`, `numbat is gray`, `numbat is gray at rinn`, `quokka is not white`, `quokka is not white at carr`, `cuscus is not green`, and `cuscus is not green at kame`. The bare eight are still printed. Neither copy is installed.

```text
maslow.exe align
```
