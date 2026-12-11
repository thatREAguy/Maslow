# Maslow v0.10.188 — Crisp

**Status:** ran on the training machine. That log is the record. The seated file was not read into the copy. The seated file was not rewritten. The locked checkpoint was not overwritten. No copy was installed. This is not a 99.4% result. This is not autonomous learning.

The gram miss was not a missing copula frame. The wide lesson already had `{entity} is {color} at {place}` and `the {entity} is {color} at {place}`. On gram, `coypu is pale at zaga` was `coypu|is|is|pale`. The overlap covered entity, context, and outcome. It did not cover relation.

One copy. The overlap now covers entity, context, relation, and outcome. The divisor is the pair count. The wide rows stay. Each open entity also got one new place of 6 to 9 letters, used in `at`, `during`, and one linking-verb `at` row. Kernel 3, 16 groups, 832 parameters, is residual and runs before kernel 5. 2,607 rows. 18 shuffled epochs. Batch 16. 2,934 steps. Cosine rate. Seed 188. Parameters 74,589. `at` rows 1,003. `during` rows 755. No mask and no alias.

| Set | Decoder | Presence | Polarity |
|---|---|---|---|
| Lesson probes, 16 | 10 of 16 | 13 of 16 | 16 of 16 |
| Anchor eight, in the lesson | 3 of 8 | 7 of 8 | 7 of 8 |
| Peak prior, 8 | 4 of 8 | 8 of 8 | 8 of 8 |
| Peak reserved, 8 | 4 of 8 | 7 of 8 | 7 of 8 |
| Fresh, 8 | 1 of 8 | 5 of 8 | 5 of 8 |
| Fronted, 6 | 6 of 6 | 6 of 6 | 6 of 6 |
| Original twenty | 1 of 20 | 1 of 20 | 3 of 20 |

`coypu is pale at zaga`, `okapi is gray at puna`, and `quoll is not blue at jebel` are exact on every reading. Gram had dropped those places. `auk`, `cay`, `bog`, and `zee` are exact on the decoder. `numbat is gray at rinn` is exact. `sike`, `carr`, and `kame` are still dropped on every reading. Empty-context rows still put `is`, the entity, or the color in the context slot. Presence clears most of those. It does not clear `okapi is gray`, which stays `okapi|gray|is|gray`. `snow is not green during daylight` is `is|daylight|is not|green`. The entity is the word `is`. `during daylight the sky is blue` is `sky|daylight|is|blue`, which is the surface span, not the route key `day`. The twenty hit is `grass is not blue during the day`. Fronted is exact on all three readings. The anchor eight were in the lesson and were not 8 of 8. Nothing was installed.

```text
maslow.exe crisp
```
