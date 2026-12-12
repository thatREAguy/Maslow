# Maslow v0.10.200 — Modes

**Status:** locked. Not yet run. This command does not train. The seated file is not read into a copy. The seated file is not rewritten. The locked checkpoint is not overwritten. The half weights are opened and not rewritten. No copy is installed. This is not a 99.4% result. This is not autonomous learning.

The half file changed two training choices at once: the context-outcome pair, and the article cap. It also changed the seed to 199. This command does not separate those. A later training run would have to keep one initialization and one lesson except for the factor being measured. That is not this command.

This command opens `maslow_v01199_half/span-half.safetensors` and scores eight reads of those weights. If that file is not on disk, it stops. It does not train a replacement.

The eight reads are the three switches:

| Pooling | Entity-context refusal | Polarity gate |
|---|---|---|
| sum | off | off |
| sum | off | on |
| sum | on | off |
| sum | on | on |
| mean | off | off |
| mean | off | on |
| mean | on | off |
| mean | on | on |

The published half decoder sum is sum, refusal off. The published half decoder mean is mean, refusal on. The published half polarity is the gate on. Presence was the same strings as the decoder. It is not a third read.

The refusal and the gate are programmed rules. The pooling is a choice of how a word's bytes are scored. The decoder does not use the gate. A delta is the later count minus the earlier count. A positive delta is more exact lines. It is not a cause by itself.

Nothing below is a score until the training machine runs it.

```text
maslow.exe modes
```
