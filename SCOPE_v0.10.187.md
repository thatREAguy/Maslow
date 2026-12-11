# Maslow v0.10.187 — Gram

**Status:** ran on the published weights and again on the training machine. The counts do not match. The training machine is the record. The seated file was not read into the copy. The seated file was not rewritten. The locked checkpoint was not overwritten. No copy was installed. This is not a 99.4% result. This is not autonomous learning.

One copy. Three changes. A grouped byte convolution before the attention block: kernel 5, 16 groups, 1,344 parameters, added to the token-plus-position sum. 2,192 rows: the 2,158 wide rows plus 34 anchor forms. The one anchor sentence that is also in the twenty was left out. 18 shuffled epochs. Batch 16. 2,466 steps. Cosine rate from 1e-3 to 0. Seed 187. Parameters 73,757. The content overlap is the inner product of the entity, context, and outcome softmax rows, at scale 1. The old 0.05 term is still in the forms loss. No mask and no alias.

| Set | Decoder | Presence | Polarity |
|---|---|---|---|
| Lesson probes, 16 | 12 of 16 | 14 of 16 | 16 of 16 |
| Anchor eight, in the lesson | 3 of 8 | 7 of 8 | 7 of 8 |
| Peak prior, 8 | 5 of 8 | 8 of 8 | 8 of 8 |
| Peak reserved, 8 | 1 of 8 | 5 of 8 | 5 of 8 |
| Fresh, 8 | 0 of 8 | 4 of 8 | 4 of 8 |
| Fronted, 6 | 6 of 6 | 6 of 6 | 6 of 6 |
| Original twenty | 1 of 20 | 1 of 20 | 2 of 20 |

`coypu is pale at zaga` was read `coypu|is|is|pale`. The place was dropped. It was not copied into the value slot. `okapi is gray at puna` and `quoll is not blue at jebel` dropped the place the same way. `civet is not green at kavir` was exact. `mink is pale at auk` dropped `auk` on the decoder and kept it on presence and polarity. Every placed fresh sentence dropped its place. Fronted was exact on all three readings. The twenty hit is `grass is not blue during the day`. `snow is not green during daylight` was read `snow|daylight|is not|green`, which is the surface span, not the route key `day`. The anchor eight were in the lesson and were not 8 of 8. Nothing was installed.

```text
maslow.exe gram
```
