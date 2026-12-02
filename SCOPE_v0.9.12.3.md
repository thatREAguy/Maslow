# Maslow v0.9.12.3 — Questions, with the other operations kept

**Status:** locked. Same 70,235 parameters. No second memory store.

Command: `maslow.exe questions`.

This command continues `maslow_v09122_reader.safetensors`. It does not continue an unsaved contrast step, and it does not replace the v0.9.11 reader, the v0.9.12 candidate, the v0.9.12.1 checkpoint, or the v0.9.12.2 checkpoint.

Question words are the lesson. Every batch also rehearses an assertion and its negation. The operation pointer is supervised on the decisive cue only: `not` for a negation, not `appears` or `by`. Validation contains assertions, negations, and questions. The validation question count chooses. A checkpoint is kept only when that count rises and assert, negate, entity, context, and value do not fall.

A step that raises the question count by giving up another field is written to `maslow_v09123_lesson.safetensors`. That file is not a checkpoint and has no authority. Fresh wording and the regression set, including `tell` and `coal appears not black by sunset`, do not choose. No fact is stored.

A score is not a promotion.
