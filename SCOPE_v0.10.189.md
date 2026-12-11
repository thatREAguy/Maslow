# Maslow v0.10.189 — Stay

**Status:** ran on the training machine. That log is the record. The seated file was not read into the copy. The seated file was not rewritten. The locked checkpoint was not overwritten. No copy was installed. This is not a 99.4% result. This is not autonomous learning.

The printed relation is role 0. On `is not` that cue is `not`. The overlap row is role 2, and crisp left it without a span target. This copy trains role 2 on the copula: `is`, including the `is` in `is not`, then `looks`, `appears`, `stays`, `seems`, or `look`. Role 0 is unchanged and is not in the overlap. Every batch is 2 of the 34 anchor rows and 14 diverse rows. Snow is one of the twenty, so it is not an anchor. Same 74,589 parameters. 2,607 rows. 18 epochs. Batch 16. 3,312 steps. Cosine rate. Seed 189. Anchors 34. `at` rows 1,003. `during` rows 755. `snow in the lesson false.` No mask and no alias.

| Set | Decoder | Presence | Polarity |
|---|---|---|---|
| Lesson probes, 16 | 9 of 16 | 12 of 16 | 15 of 16 |
| Anchor eight, in the lesson | 3 of 8 | 6 of 8 | 6 of 8 |
| Peak prior, 8 | 5 of 8 | 6 of 8 | 6 of 8 |
| Peak reserved, 8 | 2 of 8 | 5 of 8 | 5 of 8 |
| Fresh, 8 | 0 of 8 | 4 of 8 | 3 of 8 |
| Fronted, 6 | 6 of 6 | 6 of 6 | 6 of 6 |
| Original twenty | 1 of 20 | 1 of 20 | 2 of 20 |

Sum and mean agree on every count above. The role-2 target did not take context off `is`. `tenrec is pale at sike` is `tenrec|is|is|sike` on every reading. Crisp was `tenrec|is|is|pale`. `quokka is not white at carr` stayed `quokka|is|is not|white`. `cuscus is not green at kame` moved from `cuscus|green|is not|green` to `cuscus|is|is not|green`. `numbat is gray at rinn` was exact on crisp and is now `numbat|is|is|rinn` on the decoder and the presence reading. Polarity there is `numbat|is|is not|rinn`.

`coypu is pale at zaga` stayed exact on every reading. `okapi is gray at puna` is `okapi|okapi|is|gray`. `quoll is not blue at jebel` is `quoll|quoll|is not|blue`. `civet is not green at kavir` is `civet||is not|green` on the decoder and `civet|green|is not|green` on presence and polarity. Crisp had those three places exact. `auk` and `cay` stayed exact. `zebu is not white at bog` is `zebu||is not|white` on the decoder and `zebu|zebu|is not|white` on the other two. `oryx is not dark at zee` is `oryx|oryx|is not|dark` on every reading. Crisp had `bog` and `zee` exact on the decoder. The unprinted prior rows, exact on every reading, are `mink is pale`, `mink is pale at auk`, `tahr is gray`, `tahr is gray at cay`, and `zebu is not white`. The unprinted reserved rows are `coypu is pale at zaga` and `civet is not green`. Presence clears `oryx is not dark`, `coypu is pale`, `okapi is gray`, and `quoll is not blue`. It does not clear the dropped places.

`snow is not green during daylight` is `snow|daylight|is not|green` on the lesson line and on the twenty, on every reading. Crisp's entity was the word `is`. The entity came back. The context is the surface word `daylight`, not the route key `day`, so it does not count. The sentence was not in the lesson. The twenty hit is `the day sky is not gray`, read `sky|day|is not|gray` on every reading. Crisp's hit was `grass is not blue during the day`, now `grass|the|is not|blue`. Polarity also hits `the sky looks dark at night` as `sky|night|is|dark`. The decoder and presence there are `sky|night||dark`. `grass looks green during the day` is `grass|looks||green`, and polarity is `grass|looks|is|green`. `during daylight the sky is blue` is still `sky|daylight|is|blue`. Fronted is exact on all three readings. The anchor eight were in the lesson and were not 8 of 8. The log does not name which of the eight missed. Nothing was installed.

Both hashes held before and after. Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. `step 4 not this command.`

```text
maslow.exe stay
```
