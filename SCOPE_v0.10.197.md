# Maslow v0.10.197 — Firm

**Status:** ran on the training machine. That log is the record. The seated file was not read into the copy. The seated file was not rewritten. The locked checkpoint was not overwritten. No copy is installed. This is not a 99.4% result. This is not autonomous learning.

Same lesson as `none`. Same slot. Same 124,381 parameters. Seed 196, the same draw. Rows 3,515. 4,482 steps. Noun rows 135. The six-pair overlap stayed. The entity-copula pair and the entity-context pair were added again, undivided, at scale 4. The subject span was weight 2. An empty context was weight 2 on the slot. The presence head is not the printed context, so that column is the same read as the decoder. A repeated span was not refused. Twenty lesson rows 0.

| Set | Decoder | Presence | Polarity |
|---|---|---|---|
| Probes, 16 | 12 of 16 | 12 of 16 | 16 of 16 |
| Anchor eight | 8 of 8 | 8 of 8 | 8 of 8 |
| Prior, 8 | 7 of 8 | 7 of 8 | 7 of 8 |
| Reserved, 8 | 6 of 8 | 6 of 8 | 5 of 8 |
| Fresh, 8 | 7 of 8, mean 8 | 7 of 8, mean 8 | 6 of 8, mean 7 |
| Fronted, 6 | 6 of 6 | 6 of 6 | 6 of 6 |
| Twenty | 1 of 20 | 1 of 20 | 4 of 20 |

Sum and mean agree except fresh, and two twenty lines that miss on both readings. `none` was probes 12 and 16 of 16, eight 7 of 8, prior 7 of 8, reserved 2 of 8, fresh 4 of 8 and mean 5, fronted 5 of 6, and the twenty 1 and 6 of 20.

`coypu is pale` is exact. The entity is `coypu`, not `is`. `okapi is gray` and `okapi is gray at puna` are exact. `quoll is not blue` is exact. `none` had `is||is|pale` and `quoll|quoll` on the empty line. `coypu is pale at zaga` is `coypu|coypu|is|pale`. `quoll is not blue at jebel` is `quoll|quoll|is not|blue`. `civet is not green at kavir` is exact on the decoder. Polarity drops `not`, so reserved polarity is 5 of 8.

`tenrec is pale` is exact. `tenrec is pale at sike` is exact. `quokka is not white` and `quokka is not white at carr` are exact. `numbat is gray` is exact. `cuscus is not green` is exact. `cuscus is not green at kame` is exact on the decoder. Polarity drops `not`. `numbat is gray at rinn` is `numbat|rinn|is|numbat` on the sum and `numbat|rinn|is|gray` on the mean. The mean is the gold line. That is the fresh 7 and the mean 8. `none` had `sike` as `tenrec|is|is|pale`.

The eight are exact. `none` had `yew|yew|is|dark`. Fronted is 6 of 6. `none` had `opal|gray|is|gray` on `clee`. `tahr is gray at cay` is `tahr||is|gray`. The slot beat `cay`. `none` had lost `zee` and held `cay`.

The probe misses are the same empty relations: `seems` on `jasp`, and three `covers` rows. The entity and the place are the gold ones. Polarity fills `is`.

The twenty hit on the decoder is `grass is not blue during the day`. Polarity on that line drops `not`, so it is not a polarity hit. Polarity is 4 of 20: `the sky looks blue while the day lasts` is `sky|day|is|blue`, `grass looks green during the day`, `the sun looks yellow during the day`, and `the sky looks dark at night`. `night makes the sky dark` and `the night sky appears dark` are `night|night||dark`. `none` had `sky|night` and counted both as polarity. `snow looks white during the day` is `white|during||the` on the sum and `white|day||the` on the mean. Neither is the gold line. `an overcast sky looks gray` is `overcast|overcast||gray` on the sum and `overcast|gray||gray` on the mean. Lesson snow is `snow|daylight|is not|green`.

Both hashes held before and after. Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. `step 4 not this command.`

```text
maslow.exe firm
```
