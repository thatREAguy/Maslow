# Maslow v0.10.152 — Absent logit ranked above the other span

**Status:** ran on the training machine. The protocol held, including reload. The installed file was not trained. Neither copy was installed. The count stayed 70,235. Relation misses against the baseline were 0. Explicit-context regressions were 0. Phase 1 is not this command. The earlier rows stay as recorded. Step 4 stays open. This is not a 99.4% result. This is not autonomous learning.

On a negative sentence with no place, the absent logit must clear the highest other word logit by 1. A sentence that has a place does not get that term, so the token after `at` is not pushed down by it. The decoder does not look for `at`. The learning rate stays 0.001. The count stays 70,235. Only the context query is written.

The lesson is the diverse negative pairs plus twelve longer subjects, from `brine` through `turnip`. `coypu`, `basalt`, `lichen`, and `civet` stay out of it. 0.20 is a score to read afterward. It is not a trained target.

Arm B is rebuilt. The next 200 steps are the ranking pass. Relation misses and explicit-context regressions are counted. Neither count installs a file.

## What the training machine printed

The buckets match `edge`. Explicit context stayed 7 of 7 and 7 of 7. Affirmative sentences with no place stayed 4 of 4 and 4 of 4. Negative sentences with no place moved from 0 of 5 to 2 of 5 on both poolings. The reserved holdout moved from 4 of 8 to 5 of 8 on both poolings.

The two new exacts are again `silt is not white` and `oryx is not dark`. On `silt` the word mean is 0.0767 and the absent score is 0.2984. On `oryx` the highest other word is now `oryx`, mean 0.0942, and the absent score is 0.1830. `quoll is not blue` became exact on the reserved holdout: word mean 0.1273, absent 0.2838. `basalt`, `lichen`, and `civet` stayed peaked, and none of those absent scores cleared 0.20. On `basalt` the word mean is 0.1924 and the absent score is 0.0017. On `lichen` the word mean is 0.1639 and the absent score is 0.0050. On `civet` the word mean is 0.1992 and the absent score is 0.0019. `zebu` still puts the entity in the context slot: word mean 0.1981, absent 0.0579. The bare eight lines are 6 exact and 2 wrong on both poolings. Phase 1 was not closed.

```text
maslow.exe rank
```
