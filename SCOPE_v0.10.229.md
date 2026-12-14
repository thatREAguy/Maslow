# Maslow v0.10.229 — Admit

**Status:** locked. Not yet run. This command does not train. Nothing is written. PEAK stays seated. Phase 2 is not closed. This is not a 99.4% result. This is not autonomous learning.

A pair is admitted only when two different given sentences already have the same complete tuple on the pick file, before the gold step. Both reads must match. The entity, the outcome, and a non-empty context must be words in the sentence. The relation must be `is` or `is not`, and those words must be in the sentence. An empty context is allowed only when both reads say it is empty.

A repeated sentence is excluded. Agreement that appears only after the gold step is derived and excluded. No sentence is generated from a model read. Bank gold is not supplied to a loss. No update is taken, so preservation after a later update is not tested.

A third sentence with the same entity and context and a different relation or outcome refuses the pair. The missed probe `bintur is not dark at fjeld` is read again. If its context is still not `fjeld`, the conflict stays false. Context is not substituted.

```text
maslow.exe admit
```
