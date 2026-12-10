# Maslow v0.10.186 — Wide

**Status:** ran on the published weights and again on the training machine. The counts do not match. The training machine is the record. The seated file was not read into the copy. The seated file was not rewritten. The locked checkpoint was not overwritten. No copy was installed. This is not a 99.4% result. This is not autonomous learning.

The frames are the ones from v0.10.184. The lexicon is the spread list, with every scored entity and place removed. 83 entities. 42 places. 9 colors, including `pale`. 2,158 rows. Seed 186. 2,000 steps at the full rate. Parameters 72,413. The span term is the gate's existing pointer loss. No gradient was printed. The same seed did not make the two machines match.

| Set | Decoder | Presence | Polarity |
|---|---|---|---|
| Lesson probes, 16 | 7 of 16 | 11 of 16 | 14 of 16 |
| Held-out eight | 1 of 8 | 4 of 8 | 2 of 8 |
| Peak prior, 8 | 4 of 8 | 7 of 8 | 6 of 8 |
| Peak reserved, 8 | 1 of 8 | 4 of 8 | 2 of 8 |
| Fresh, 8 | 2 of 8 | 4 of 8 | 0 of 8 |
| Fronted, 6 | 5 of 6 | 5 of 6 | 4 of 6 |
| Original twenty | 0 of 20 | 0 of 20 | 0 of 20 |

The four prior sentences with a place were exact on the decoder: `auk`, `cay`, `bog`, and `zee`. The four without a place still put a word in the context slot. Presence cleared three of those four. `during scaw the nard is gray`, `during wham the onyx is blue`, `during clee the opal is gray`, and `during puna the okapi is gray` were exact. `during venn the oboe is dark` put `oboe` in the value slot. The twenty were not closed. `snow is not green during daylight` was read `snow|daylight|is not|green`, which is the surface span, not the route key `day`.

The pointer loss trains entity, context, and outcome only, and it skips the context row when the context span is empty. An empty-context sentence therefore gets no gradient that tells the context pointer to point nowhere. The exclusivity term is scaled by 0.05. Nothing was installed.

```text
maslow.exe wide
```
