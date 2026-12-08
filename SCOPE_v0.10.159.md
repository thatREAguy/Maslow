# Maslow v0.10.159 — Full block, length-matched pairs

**Status:** ran on the training machine. The protocol held, including reload. The installed file was not trained. Nothing was installed. The count stayed 70,235. Relation misses were 0. Explicit-context regressions were 1. Phase 1 is not this command. The earlier rows stay as recorded. Step 4 stays open. This is not a 99.4% result. This is not autonomous learning.

The trace on the installed file left a gradient on every block projection. This step writes all of them: query, key, value, attention output, both feed-forward layers, and the context row. The other role rows stay put. The byte embeddings and the position embeddings stay put.

The context batch is 18 pairs. Each pair is one placed sentence and one unplaced color of the same length, 19 or 20 bytes. On the placed sentence, `at ` is bytes 13 through 15 and the place starts at byte 16. On the unplaced sentence, the color starts at byte 14, so bytes 16 through 18 are the color. `tahr is gray at cay`, `basalt is not black`, `lichen is not yellow`, and `civet is not green` are not in the lesson. A diverse place replay is mixed in so the relation loss still sees an explicit place. The traced sentences are scored, not trained.

## What the training machine printed

The other role rows and both embedding tables stayed put. Affirmative sentences with no place stayed 4 of 4 and 4 of 4. Explicit context moved from 7 of 7 to 6 of 7 on both poolings. The lost row is `tahr is gray at cay`: the context came back empty. `mink is pale at auk` has the same byte layout and stayed exact. Negative sentences with no place moved from 0 of 5 to 4 of 5 on both poolings. The reserved holdout stayed 5 of 8 on both poolings.

The four new exacts are `silt is not white`, `lichen is not yellow`, `zebu is not white`, and `oryx is not dark`. On `silt` the word mean is 0.0531 and the absent score is 0.6174. On `lichen` the word mean is 0.0634 and the absent score is 0.4783. On `zebu` the highest other word is `zebu`, mean 0.1661, and the absent score is 0.1922. On `oryx` the word mean is 0.0691 and the absent score is 0.4037. `quoll is not blue` was exact on the reserved holdout: word mean 0.0499, absent 0.6760. `basalt` and `civet` stayed peaked. On `basalt` the word mean is 0.1360 and the absent score is 0.0522. On `civet` the word mean is 0.1843 and the absent score is 0.0632. The bare eight lines are 7 exact and 1 wrong on both poolings. Phase 1 was not closed.

```text
maslow.exe block
```
