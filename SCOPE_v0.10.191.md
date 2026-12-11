# Maslow v0.10.191 — Skip

**Status:** ran on the training machine. That log is the record. The seated file was not read into the copy. The seated file was not rewritten. The locked checkpoint was not overwritten. No copy is installed. This is not a 99.4% result. This is not autonomous learning.

Presence blanking stayed. The margin was 0.5. The decoder context was not copied over the gate. Overlap scale stayed 4. Role 0 stayed out. Four forms extras that name `daylight` were dropped. Anchors 30. `during the` rows 332. `in` rows 249. Rows 3,184. 18 epochs. Batch 16, two anchors and 14 diverse. 4,068 steps. Parameters 74,589. Seed 191. `daylight added false.` `snow in the lesson false.` `eight character fronted already true.`

| Set | Decoder | Presence | Polarity |
|---|---|---|---|
| Lesson probes, 16 | 16 of 16 | 16 of 16 | 16 of 16 |
| Anchor eight, in the lesson | 6 of 8 | 7 of 8 | 7 of 8 |
| Peak prior, 8 | 7 of 8 | 8 of 8 | 8 of 8 |
| Peak reserved, 8 | 7 of 8 | 7 of 8 | 7 of 8 |
| Fresh, 8 | 0 of 8 | 3 of 8 | 3 of 8 |
| Fronted, 6 | 6 of 6 | 6 of 6 | 6 of 6 |
| Original twenty | 1 of 20 | 1 of 20 | 3 of 20 |

Sum and mean agree on every count above. `part` was probes 13, 13, and 16 of 16, eight 6, 7, and 7 of 8, prior 7, 8, and 8 of 8, reserved 7, 7, and 7 of 8, fresh 8, 6, and 6 of 8, fronted 6, 6, and 5 of 6, and the twenty 1, 1, and 3 of 20.

Fresh is the regression. The decoder is 0 of 8. `part` was 8 of 8. `tenrec is pale at sike`, `numbat is gray at rinn`, and `cuscus is not green at kame` are `tenrec|is|is|pale`, `numbat|is|is|gray`, and `cuscus|is|is not|green` on every reading. The place is not blanked. The context is `is`. `quokka is not white at carr` is `quokka|is|is not|carr` on every reading. The outcome is the place. Presence is 3 of 8 because the empty rows `tenrec is pale`, `quokka is not white`, and `cuscus is not green` are exact once the gate blanks them. The decoder still puts `is` in those contexts. `numbat is gray` is `numbat|is|is|gray` on presence as well.

`tahr is gray at cay` is exact on every reading. `part` had blanked `cay` on the decoder. The prior decoder miss moved to `mink is pale at auk`, read `mink||is|pale` on the decoder. Presence and polarity keep `auk`. `coypu is pale at zaga` is exact on every reading. `part` had read `coypu||is|zaga`. `puna` and `kavir` stay exact. `quoll is not blue at jebel` is `quoll||is not|blue` on the decoder. Presence and polarity keep `jebel`. `coypu is pale` is exact on the decoder and `coypu|pale|is|pale` on presence and polarity. The other prior and reserved rows are exact on every reading, including `bog` and `zee`. The log does not name which of the anchor eight missed.

Fronted is 6 of 6 on every reading. `part` had flipped `during venn the oboe is dark` to `is not` on polarity. No fronted line was printed.

The twenty hit on every reading is `grass is not blue during the day`. Polarity also hits `grass looks green during the day` and `the sky looks dark at night`. Those two are `grass|day||green` and `sky|night||dark` on the decoder. `part` had hit `the day sky is not gray` on every reading. `skip` reads that sentence `sky|day|is|gray` on the decoder, `sky||is|gray` on presence, and `sky||is not|gray` on polarity. `snow looks white during the day` is `during|day||white`. `part` had `snow|day||white`. `the sun looks yellow during the day` is `the|day||yellow`. `during daylight the sky is blue` is `sky|daylight|is|blue`. `part` had `the|daylight|is|blue`. The context is still the surface word, not the route key `day`, so it does not count. Lesson snow is `snow|daylight|is not|green` on every reading. Twenty lesson rows 0.

`daylight sky is not gray` is the one line where sum and mean differ. The sum entity is `daylight`. The mean entity is `sky`. Neither matches gold. The counts above still agree.

Both hashes held before and after. Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. `step 4 not this command.`

```text
maslow.exe skip
```
