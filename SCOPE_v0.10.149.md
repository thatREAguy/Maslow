# Maslow v0.10.149 — Absent context under negation

**Status:** ran on the training machine. The protocol held, including reload. The installed file was not trained. Neither copy was installed. The count stayed 70,235. Relation misses against the baseline were 0. Explicit-context regressions were 0. Phase 1 is not this command. Step 4 stays open. This is not a 99.4% result. This is not autonomous learning.

The parameter count stays 70,235. Only the context query is written. The backbone stays detached. The other role rows are checked.

The baseline is arm B again: 200 steps on the four place pairs. The next 200 steps start from that copy. The lesson is the diverse pairs in four forms: affirmative and negative, with a place and without one. The bare eight, the prior holdout, and the reserved holdout are not in that lesson.

Both poolings are scored. For a negative sentence with no place, the absent-class score is printed next to the highest context-word score. Relation misses against the baseline are counted. An explicit-context sentence that the baseline had exact and the next copy misses is counted as a regression. Neither count installs a file.

## What the training machine printed

The rebuilt baseline matched the earlier arm B buckets. The next copy did not move a relation and did not lose an explicit context.

| Set | Baseline sum | Baseline mean | Next sum | Next mean |
|---|---|---|---|---|
| Explicit context | 7 of 7 | 7 of 7 | 7 of 7 | 7 of 7 |
| Affirmative, no place | 4 of 4 | 4 of 4 | 4 of 4 | 4 of 4 |
| Negative, no place | 0 of 5 | 0 of 5 | 0 of 5 | 1 of 5 |
| Reserved | 3 of 8 | 4 of 8 | 3 of 8 | 5 of 8 |

The one new mean exact in the known negative set is `silt is not white`. Its mean absent score rose above the word: word `white` 0.1335, absent 0.1598. The sum did not: word `white` 0.6674, absent 0.1598. `quoll is not blue` did the same on the reserved set and is the extra reserved mean. `basalt`, `lichen`, and `civet` barely moved. On `lichen` the sum word is 0.9888 and the absent score is 0.0031. `oryx` is the closest remaining mean miss: word `dark` 0.1291, absent 0.1147. Phase 1 was not closed.

```text
maslow.exe gap
```
