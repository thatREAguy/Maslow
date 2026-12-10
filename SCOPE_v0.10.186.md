# Maslow v0.10.186 — Wide

**Status:** ran on the published weights. The seated file was not read into the copy. The seated file was not rewritten. The locked checkpoint was not overwritten. No copy was installed. This is not a 99.4% result. This is not autonomous learning.

The frames are the ones from v0.10.184. The lexicon is the spread list, with every scored entity and place removed. 83 entities. 42 places. 9 colors, including `pale`. 2,158 rows. Seed 186. 2,000 steps at the full rate. Parameters 72,413. The span term is the gate's existing pointer loss. No second span loss was added. The same seed will not make a later machine match this log.

| Set | Decoder | Presence | Polarity |
|---|---|---|---|
| Lesson probes, 16 | 9 of 16 | 11 of 16 | 14 of 16 |
| Held-out eight | 1 of 8 | 6 of 8 | 4 of 8 |
| Peak prior, 8 | 3 of 8, mean 2 of 8 | 4 of 8 | 5 of 8 |
| Peak reserved, 8 | 3 of 8 | 6 of 8 | 4 of 8 |
| Fresh, 8 | 2 of 8 | 3 of 8, mean 2 of 8 | 3 of 8, mean 1 of 8 |
| Fronted, 6 | 2 of 6, mean 3 of 6 | 2 of 6, mean 3 of 6 | 2 of 6, mean 3 of 6 |
| Original twenty | 1 of 20 | 1 of 20 | 1 of 20 |

`during wham the onyx is blue` and `during clee the opal is gray` were exact. `grass is not blue during the day` was exact as `grass|day|is not|blue`. `mink is pale at auk` kept `pale` and still missed `auk` (`mink|is|is|pale`). The held-out eight and the twenty were not closed. Nothing was installed.

```text
maslow.exe wide
```
