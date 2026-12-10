# Maslow v0.10.187 — Gram

**Status:** ran on the published weights. The seated file was not read into the copy. The seated file was not rewritten. The locked checkpoint was not overwritten. No copy was installed. This is not a 99.4% result. This is not autonomous learning.

One copy. Three changes. A grouped byte convolution before the attention block: kernel 5, 16 groups, 1,344 parameters, added to the token-plus-position sum. 2,192 rows: the 2,158 wide rows plus 34 anchor forms. The one anchor sentence that is also in the twenty was left out. 18 shuffled epochs. Batch 16. 2,466 steps. Cosine rate from 1e-3 to 0. Seed 187. Parameters 73,757. The content overlap is the inner product of the entity, context, and outcome softmax rows, at scale 1. The old 0.05 term is still in the forms loss. No mask and no alias. The same seed will not make a later machine match this log.

| Set | Decoder | Presence | Polarity |
|---|---|---|---|
| Lesson probes, 16 | 9 of 16 | 12 of 16 | 13 of 16 |
| Anchor eight, in the lesson | 2 of 8 | 5 of 8 | 5 of 8 |
| Peak prior, 8 | 5 of 8 | 8 of 8 | 8 of 8 |
| Peak reserved, 8 | 1 of 8 | 5 of 8 | 5 of 8 |
| Fresh, 8 | 2 of 8 | 5 of 8 | 5 of 8 |
| Fronted, 6 | 6 of 6 | 6 of 6 | 5 of 6 |
| Original twenty | 1 of 20 | 1 of 20 | 3 of 20 |

`coypu is pale at zaga` is still `coypu|zaga|is|zaga`. The overlap term did not stop that shared peak. `during venn the oboe is dark` is exact on the decoder and wrong on polarity (`is not`). The twenty hit is `grass is not blue during the day`. `snow is not green during daylight` was read `snow|daylight|is not|green`, which is the surface span, not the route key `day`. The anchor eight were in the lesson and were not 8 of 8. Nothing was installed.

```text
maslow.exe gram
```
