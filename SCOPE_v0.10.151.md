# Maslow v0.10.151 — Context penalty off the token after `at`

**Status:** ran on the training machine. The protocol held, including reload. The installed file was not trained. Neither copy was installed. The count stayed 70,235. Relation misses against the baseline were 0. Explicit-context regressions were 0. Phase 1 is not this command. The earlier rows stay as recorded. Step 4 stays open. This is not a 99.4% result. This is not autonomous learning.

The decoder does not look for `at`. During the negative-pair steps, the context query is penalized when its logit is positive on a word that is not immediately after `at`. The token after `at` is not penalized. There is no place list. The count stays 70,235. Only the context query is written.

Arm B is rebuilt, then the next 200 steps use that penalty on the same negative pairs. The bare eight and both holdouts stay out of the lesson. Relation misses and explicit-context regressions are counted. Neither count installs a file.

## What the training machine printed

The penalty did not change the bucket counts from `norm`. Explicit context stayed 7 of 7 and 7 of 7. Affirmative sentences with no place stayed 4 of 4 and 4 of 4. Negative sentences with no place moved from 0 of 5 to 2 of 5 on both poolings. The reserved holdout moved from 4 of 8 to 5 of 8 on both poolings.

The two new exacts are again `silt is not white` and `oryx is not dark`. On `silt` the word mean is 0.0899 and the absent score is 0.1989. On `oryx` the word mean is 0.0867 and the absent score is 0.1555. `quoll is not blue` became exact on the reserved holdout: word mean 0.1244, absent 0.2536. `basalt`, `lichen`, and `civet` stayed peaked. On `basalt` the word mean is 0.1914 and the absent score is 0.0015. On `lichen` the word mean is 0.1620 and the absent score is 0.0063. On `civet` the word mean is 0.1992 and the absent score is 0.0018. `zebu` still puts the entity in the context slot: word mean 0.1793, absent 0.0542. The bare eight lines are 6 exact and 2 wrong on both poolings. Phase 1 was not closed.

```text
maslow.exe edge
```
