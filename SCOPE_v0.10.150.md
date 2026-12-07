# Maslow v0.10.150 — Length-normalized absent comparison

**Status:** ran on the training machine. The protocol held, including reload. The installed file was not trained. Neither copy was installed. The count stayed 70,235. Relation misses against the baseline were 0. Explicit-context regressions were 0. Phase 1 is not this command. The earlier rows stay as recorded. Step 4 stays open. This is not a 99.4% result. This is not autonomous learning.

The sum decision now divides a word's byte total by its length before comparing it with the absent class. The absent logit is not scaled a second time. A long color no longer wins only because it has more bytes. The rule does not look for `at`.

Arm B is rebuilt with the previous context loss and then scored under the new comparison. The next 200 steps write only the context query. The lesson is negative pairs from the diverse lexicon: `X is not Y` beside `X is not Y at Z`. The bare eight and both holdouts stay out of that lesson. The loss adds a term that makes the absent score beat a word's mean when the place is missing, and makes the place's mean beat absent when the place is written.

The count stays 70,235. Relation misses and explicit-context regressions are counted against the rebuilt baseline. Neither count installs a file.

## What the training machine printed

On the rebuilt baseline the five negative sentences with no place stayed wrong. Their absent scores were already below the word mean, so dividing the sum by length did not change those five decisions. `okapi is gray` became exact on the sum as well as the mean. The reserved baseline was 4 of 8 and 4 of 8.

| Set | Baseline sum | Baseline mean | Next sum | Next mean |
|---|---|---|---|---|
| Explicit context | 7 of 7 | 7 of 7 | 7 of 7 | 7 of 7 |
| Affirmative, no place | 4 of 4 | 4 of 4 | 4 of 4 | 4 of 4 |
| Negative, no place | 0 of 5 | 0 of 5 | 2 of 5 | 2 of 5 |
| Reserved | 4 of 8 | 4 of 8 | 5 of 8 | 5 of 8 |

The two new exacts are `silt is not white` and `oryx is not dark`. On `silt` the word mean is 0.0990 and the absent score is 0.1866. On `oryx` the word mean is 0.0945 and the absent score is 0.1361. `quoll is not blue` did the same on the reserved holdout: word mean 0.1406, absent 0.2183. Sum and mean agreed on each of those. `basalt`, `lichen`, and `civet` stayed peaked. On `lichen` the word mean is 0.1638 and the absent score is 0.0037. On `civet` the word mean is 0.1995 and the absent score is 0.0010. `zebu` still puts the entity in the context slot: word mean 0.1916, absent 0.0408. The bare eight lines are 6 exact and 2 wrong on both poolings. Phase 1 was not closed.

```text
maslow.exe norm
```
