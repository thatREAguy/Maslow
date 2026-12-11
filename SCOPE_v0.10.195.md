# Maslow v0.10.195 — Second

**Status:** ran on the training machine. That log is the record. The seated file was not read into the copy. The seated file was not rewritten. The locked checkpoint was not overwritten. No copy is installed. This is not a 99.4% result. This is not autonomous learning.

Two blocks. Width 64. 124,317 parameters. The seated reader stayed one block. The lesson was the `keep` lesson: `makes` 259, `covers` 259, `while` 259. The bare prenominal was not added. Four `daylight` paraphrases were dropped. Anchors 30. Rows 3,515. 18 epochs. Batch 16, two anchors and 14 diverse. 4,482 steps. Seed 195. Role 3's context span was added again. It was already in the forms loss. Twenty lesson rows 0.

The plain read is the decoder `noun` used. The apart read refuses a repeated content word. That refusal is a programmed rule. It is not a learned place.

| Set | Decoder | Presence | Polarity |
|---|---|---|---|
| Plain probes, 16 | 11 of 16 | 11 of 16 | 15 of 16 |
| Anchor eight, plain | 8 of 8 | 8 of 8 | 8 of 8 |
| Plain prior, 8 | 5 of 8 | 8 of 8 | 8 of 8 |
| Plain reserved, 8 | 5 of 8 | 7 of 8 | 7 of 8 |
| Plain fresh, 8 | 3 of 8 | 4 of 8 | 4 of 8 |
| Plain fronted, 6 | 6 of 6 | 6 of 6 | 6 of 6 |
| Plain twenty | 1 of 20 | 1 of 20 | 7 of 20, mean 8 |
| Apart prior, reserved, fronted | 8 of 8, 8 of 8, 6 of 6 | same | same |
| Apart fresh, 8 | 7 of 8 | 6 of 8 | 6 of 8 |
| Apart twenty | 1 of 20 | 1 of 20 | 7 of 20, mean 8 |

Sum and mean agree except the twenty polarity. `keep` was probes 10, 12 and 11, 16 and 15, eight 6, 7, and 7 of 8, prior 6 of 8, reserved 5 and 4 of 8, fresh 2 and 4 of 8, fronted 3 of 6, and the twenty 2, 2, and 5 of 20. `noun` fresh presence was 8 of 8. `noun` fronted was 6 of 6.

The anchor eight are exact on the plain read. `keep` was 6, 7, and 7 of 8. Fronted is 6 of 6 on the plain read. `keep` had put `during` in the context on `scaw` and `clee`. That did not happen here.

`coypu is pale at zaga` is exact on the plain read. The copy is on `coypu is pale`, which is `coypu|coypu|is|pale` on the decoder and `coypu||is|pale` on presence. `quoll is not blue at jebel` is `quoll|quoll|is not|blue` on every plain reading. `mink is pale`, `zebu is not white`, and `oryx is not dark` are the same shape: the decoder copies the name, and presence blanks it. Prior presence is 8 of 8. The decoder is 5 of 8.

`numbat is gray at rinn`, `cuscus is not green`, and `cuscus is not green at kame` are exact on the plain read. `tenrec is pale` and `tenrec is pale at sike` are `tenrec|tenrec|is|pale` on every plain reading. `sike` did not hold. `quokka is not white` and `quokka is not white at carr` are `quokka|quokka|is not|white`. `numbat is gray` is `numbat|numbat|is|gray` on the decoder and exact on presence.

The plain twenty hit on every reading is `grass is not blue during the day`. `keep` also had `the day sky is not gray`. That line is now `sky||is not|gray` on the decoder and `sky|gray|is not|gray` on presence. The context is the color. Polarity sum is 7 of 20: `grass looks green during the day`, `snow looks white during the day`, `the sun looks yellow during the day`, `the sky looks dark at night`, `night makes the sky dark`, `grass is not blue during the day`, and `the night sky appears dark`. The first four of those, and the night line, are empty relation on the decoder. `night makes the sky dark` is `sky|night||dark`. `keep` had `night|night||makes`.

`the sky looks blue while the day lasts` is the line where sum and mean differ. The sum is `sky|lasts||blue`. The mean is `sky|day||blue`. Mean polarity is `sky|day|is|blue`. That is the eighth polarity hit. It is not a sum hit. `green covers the grass in daylight` is `grass|daylight||green`. The entity is `grass`. The context is the surface word. `daylight makes the sun yellow` is `sun|daylight||yellow`. Lesson snow is `snow|daylight|is not|green` on every reading.

`agar is blue` is `blue||is|blue` on every plain reading. The entity is the color. That is the polarity miss. The other probe misses are empty relation on `seems` and on three `covers` rows. The entity and the place are the gold ones there. Polarity fills `is`.

The apart read is the rule. Prior and reserved print no misses, so they are 8 of 8. On `jebel` the rule took the other noun. That is not a learned place. On fresh, the decoder is 7 of 8 because copied contexts were blanked. `tenrec is pale at sike` is `tenrec||is|pale` on that decoder. Presence is `tenrec|sike|is|pale` there, and `tenrec|pale|is|` on `tenrec is pale`. The outcome is empty. `quokka is not white` is `quokka|white|is not|` on presence. The color was taken as the context, so the outcome yielded. Apart twenty stays 1 of 20. `gray is the color of an overcast sky` becomes `gray|sky|is|the`. The rule moved the outcome off `gray`.

Both hashes held before and after. Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. `step 4 not this command.`

```text
maslow.exe second
```
