# Maslow v0.10.158 — Trace, no training

**Status:** ran on the training machine. The protocol held, including reload. The installed file was not trained. No weight was written. The decoder was unchanged. Phase 1 is not this command. The earlier rows stay as recorded. Step 4 stays open. This is not a 99.4% result. This is not autonomous learning.

The five sentences are `tahr is gray at cay`, `basalt is not black`, `lichen is not yellow`, `civet is not green`, and `silt is not white`. `silt` is the control that already reads as absent. The other four are the rows the later passes did not move, plus the short place that the query pass dropped.

The trace prints the existing decoder decision, the per-byte context logit and probability, the byte and position embedding norms, the query, key, and value norms, the feed-forward hidden norm, the attention mass on the place and on the competing word, and the gradient size of the existing context loss. The gradient is not applied. A trace forward that does not match the real backbone stops the command. The count stays 70,235.

## What the training machine printed

No weight changed. `tahr is gray at cay` was exact on both poolings. The place mean on `cay` was 0.3284. The last byte, `y`, had probability 0.8381. The competing word `gray` had mean 0.0009. The absent score was 0.0030. The choice loss was 0.0150. The rank term was 0. The gradient sizes were small: key 0.078, value 0.028, query 0.074, output 0.023, and the context row 0.071.

`basalt is not black`, `lichen is not yellow`, `civet is not green`, and `silt is not white` were not exact on this file. Each put the color in the context slot on both poolings. The absent scores were 0.0000, 0.0005, 0.0001, and 0.0244. The color means were 0.1982, 0.1664, 0.1998, and 0.1920. One byte held most of the probability: `c` in `black` at 0.8392, `o` in `yellow` at 0.9515, `n` in `green` at 0.9986, and `h` in `white` at 0.6771. The choice losses were 10.4961, 7.6020, 9.3336, and 3.7140. The rank terms were 6.7143, 3.5695, 2.6021, and 1.6061. The context-row gradients were 19.45, 14.37, 16.41, and 14.65. The key, value, query, attention output, and both feed-forward layers also had gradients between 2.9 and 8.8. The other role rows were 0 on every sentence. `silt` was not an exact control on the installed file.

```text
maslow.exe trace
```
