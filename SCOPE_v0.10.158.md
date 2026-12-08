# Maslow v0.10.158 — Trace, no training

**Status:** built. Not run. The installed file is not trained. Nothing is installed. No weight is written. The decoder is unchanged. The v0.10.157 rows stay as recorded. Phase 1 is not this command. Step 4 stays open. This is not a 99.4% result. This is not autonomous learning.

The five sentences are `tahr is gray at cay`, `basalt is not black`, `lichen is not yellow`, `civet is not green`, and `silt is not white`. `silt` is the control that already reads as absent. The other four are the rows the later passes did not move, plus the short place that the query pass dropped.

The trace prints the existing decoder decision, the per-byte context logit and probability, the byte and position embedding norms, the query, key, and value norms, the feed-forward hidden norm, the attention mass on the place and on the competing word, and the gradient size of the existing context loss. The gradient is not applied. A trace forward that does not match the real backbone stops the command. The count stays 70,235.

```text
maslow.exe trace
```
