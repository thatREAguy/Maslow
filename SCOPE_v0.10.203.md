# Maslow v0.10.203 — Band

**Status:** ran on the training machine. That log is the record. This command did not train. The seated file was not rewritten. The locked checkpoint was not overwritten. The pick files were not rewritten. No copy is installed. This is not a 99.4% result. This is not autonomous learning.

The choice was the mean decoder on 48 rows: 16 bare, 16 placed, 16 fronted, 24 of them negated. The old sixteen was printed and did not choose. A floor of 3,200 was printed and did not choose. Ties took the later step. Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both held after the run.

| Seed | Chosen step | Structural | Floor step | Floor structural | Old dev at the chosen step |
|---|---|---|---|---|---|
| 199 | 3200 | 43 of 48 | 3200 | 43 of 48 | 14 of 16 |
| 211 | 2000 | 46 of 48 | 4824 | 43 of 48 | 14 of 16 |
| 223 | 1600 | 41 of 48 | 4824 | 38 of 48 | 13 of 16 |

Seed 223 at step 400 was the old-dev choice, 16 of 16, and only 37 of 48 on this split. Fronted there was 7 of 16. The structural peak is step 1600, not step 400. Fronted on the split is 12 of 16 at that step and still 12 of 16 at step 4,824.

The suite scores, rules off. Decoder sum and mean. Where polarity differs, it is written.

| Seed | File | Eight | Fresh | Reserved | Fronted | Twenty polarity |
|---|---|---|---|---|---|---|
| 199 | step 3200 | 8 | 3, polarity 2 | 7 | 6 | 5 |
| 211 | step 2000 | 8 | 2 | 7 | 6, polarity 5 | 5 |
| 211 | step 4824 | 8 | 2 | 7 | 6 | 5 |
| 223 | step 1600 | 7 | 3, polarity 1 | 6, polarity 5 | 3 | 7 |
| 223 | step 4824 | 7 | 5, polarity 1 | 7 | 6 | 7 |

Seed 223 at the structural peak is fresh 3 of 8 and fronted 3 of 6. The same seed at the last step is fresh 5 of 8 and fronted 6 of 6. The split's own fronted rows do not move between those two files. Both are 12 of 16. The real fronted suite does move. Selecting on the split picks the worse suite file.

Seed 211 at 46 of 48 is fresh 2 of 8, the same as its last step. Fronted polarity there is 5 of 6. The last step is 6 of 6.

No chosen file is fresh 8 of 8. The best fresh in this log is the last step of seed 223, 5 of 8, which was already recorded. A protocol PASS is not a score.

```text
maslow.exe band
```
