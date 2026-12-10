# Maslow v0.10.178 — Pin

**Status:** ran on the published weights, then on the training machine. The two logs match. The seated file was not rewritten. The locked checkpoint was not overwritten. No copy was installed. The documents are fixtures. This is not a 99.4% result. This is not autonomous learning.

`lift` did not train on the snow sentence alone. Its replay was 9 rows: the eight and one new row, in equal turns. The eight still fell from 8 of 8 to 5 of 8. Mixing them in was not enough.

`daylight` starts at byte 25. Only its last byte is past the old window. Copying position row 31 into rows 32 through 63 did not change the unread copy. It still read `snow|during|is not|green`, and the eight stayed 8 of 8.

| Arm | Snow | Eight |
|---|---|---|
| Carry, no steps | `snow\|during\|is not\|green` | 8 of 8 |
| Slow. Batch is 1 new and 7 old. Rate is one tenth. No exclusivity penalty. | `snow\|daylight\|is not\|green` | 7 of 8. Miss: `yew is dark at dusk` became `yew\|\|is\|dark`. |
| Tail only. Shared weights frozen. | `snow\|during\|is not\|green` | 8 of 8 |
| Same slow batch, plus the grammar line `snow is not green at day` | Observed sentence stayed `snow\|during\|is not\|green`. The grammar line read `snow\|day\|is not\|green`. | 7 of 8. Same `yew` miss. |

The new position rows, trained alone, do not move the context pointer. The grammar line does not teach the observed sentence. One tenth of the learning rate, with a 1-and-7 batch and no exclusivity penalty, keeps one more of the eight than `lift` and still learns `daylight`. It does not hold 8 of 8.

```text
maslow.exe pin
```
