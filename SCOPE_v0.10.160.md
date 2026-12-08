# Maslow v0.10.160 — Gray at a c-place, next to not-black

**Status:** ran on the training machine. The protocol held, including reload. The installed file was not trained. Nothing was installed. The count stayed 70,235. Relation strings differed on 2 rows. Explicit-context regressions were 1. Phase 1 is not this command. The earlier rows stay as recorded. Step 4 stays open. This is not a 99.4% result. This is not autonomous learning.

`block` moved four of the five unplaced negatives and dropped `tahr is gray at cay`. `mink is pale at auk` uses the same byte offsets and stayed exact. This step keeps that full-block update and adds six pairs. Each pair is `X is gray at <c-place>` and `Y is not black`, both 19 bytes, in the same batch as the earlier pairs. `at ` is bytes 13 through 15. The place starts at byte 16. The color starts at byte 14. `cay` is not the place. `basalt` is not the subject. The traced sentences are scored, not trained.

## What the training machine printed

The other role rows and both embedding tables stayed put. Affirmative sentences with no place stayed 4 of 4 and 4 of 4. Explicit context moved from 7 of 7 to 6 of 7 on both poolings. The lost row is again `tahr is gray at cay`: the context came back empty. `mink is pale at auk` stayed exact. Negative sentences with no place moved from 0 of 5 to 4 of 5 on both poolings. The reserved holdout was 5 of 8 on the sum and 7 of 8 on the mean.

The four exact unplaced negatives are again `silt is not white`, `lichen is not yellow`, `zebu is not white`, and `oryx is not dark`. On `silt` the word mean is 0.0540 and the absent score is 0.6000. On `lichen` the word mean is 0.0838 and the absent score is 0.3873. On `zebu` the word mean is 0.1352 and the absent score is 0.2617. On `oryx` the word mean is 0.0659 and the absent score is 0.4545. `quoll is not blue` was exact: word mean 0.0401, absent 0.7146. `basalt` and `civet` stayed peaked. On `basalt` the word mean is 0.1337 and the absent score is 0.0792. On `civet` the word mean is 0.1829 and the absent score is 0.0706. The two relation differences are the mean on `coypu is pale` and `coypu is pale at zaga`. Both moved from an empty relation to `is`. The sum on those two rows stayed empty. No relation that the baseline already had as `is` or `is not` was lost. The bare eight lines are 7 exact and 1 wrong on both poolings. Phase 1 was not closed.

```text
maslow.exe gray
```
