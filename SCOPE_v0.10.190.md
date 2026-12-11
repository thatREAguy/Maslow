# Maslow v0.10.190 — Part

**Status:** ran on the training machine. That log is the record. The seated file was not read into the copy. The seated file was not rewritten. The locked checkpoint was not overwritten. No copy is installed. This is not a 99.4% result. This is not autonomous learning.

The overlap of roles 1, 2, 3, and 4 is scale 4. Role 0 stays out. The decoder context is trained on the marked place, or on the absent logit when the span is empty. Role 2 still learns the copula. Same 74,589 parameters. 2,607 rows. 18 epochs. Batch 16. 3,312 steps. Cosine rate. Seed 190. Anchors 34. `at` rows 1,003. `during` rows 755. Pale lesson rows 282. `colors changed false.` `pale added false.` `snow in the lesson false.` No mask and no alias.

| Set | Decoder | Presence | Polarity |
|---|---|---|---|
| Lesson probes, 16 | 13 of 16 | 13 of 16 | 16 of 16 |
| Anchor eight, in the lesson | 6 of 8 | 7 of 8 | 7 of 8 |
| Peak prior, 8 | 7 of 8 | 8 of 8 | 8 of 8 |
| Peak reserved, 8 | 7 of 8 | 7 of 8 | 7 of 8 |
| Fresh, 8 | 8 of 8 | 6 of 8 | 6 of 8 |
| Fronted, 6 | 6 of 6 | 6 of 6 | 5 of 6 |
| Original twenty | 1 of 20 | 1 of 20 | 3 of 20 |

Sum and mean agree on every count above. `stay` was probes 9, 12, and 15 of 16, eight 3, 6, and 6 of 8, prior 5, 6, and 6 of 8, reserved 2, 5, and 5 of 8, fresh 0, 4, and 3 of 8, fronted 6 of 6 on every reading, and the twenty 1, 1, and 2 of 20.

`tenrec is pale at sike` is exact on the decoder and `tenrec||is|pale` on presence and polarity. `cuscus is not green at kame` is exact on the decoder and `cuscus||is not|green` on the other two. `numbat is gray at rinn` and `quokka is not white at carr` are exact on every reading. On `stay` those four sat on `is`. `puna`, `jebel`, and `kavir` are exact on every reading. `stay` had dropped them. `coypu is pale at zaga` is `coypu||is|zaga` on every reading. The outcome is the place. `stay` had that sentence exact. `tahr is gray at cay` is `tahr||is|gray` on the decoder. Presence and polarity keep `cay`. The other seven prior rows are exact on every reading, including `bog` and `zee`.

The three probe misses are empty relation on `appears`, `looks`, and `seems`. `the farl appears white during ruel` is `farl|ruel||white`. `the knur seems yellow during poll` is `knur|poll||yellow`. `the hasp looks white` is `hasp|||white`. Polarity fills `is` on all three. The places are kept. `during venn the oboe is dark` is exact on the decoder and the presence reading. Polarity flips it to `oboe|venn|is not|dark`.

`snow is not green during daylight` is `snow|daylight|is not|green` on every reading. The context is the surface word `daylight`, not the route key `day`, so it does not count. The twenty hit on every reading is `the day sky is not gray`. Polarity also hits `the sky looks dark at night` and `snow looks white during the day`, read `snow|day|is|white`. The decoder there is `snow|day||white`. `during daylight the sky is blue` is `the|daylight|is|blue`. The entity is `the`. The anchor eight were in the lesson and were not 8 of 8. The log does not name which of the eight missed. Nothing was installed.

Both hashes held before and after. Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. `step 4 not this command.`

```text
maslow.exe part
```
