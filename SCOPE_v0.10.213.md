# Maslow v0.10.213 — Size

**Status:** ran on the training machine. That log is the record. This command did not train. Each raw step was restored. No checkpoint was written. The seated file was not rewritten. The locked checkpoint was not overwritten. The pick files were not rewritten. No copy is installed. This is not a 99.4% result. This is not autonomous learning.

Seed 211, step 2000, 124,381 parameters. Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both held. The in-memory slot on `tenrec is pale` was 0.002845 after the probes.

The control step of 0 moves nothing. `moved 0`.

| Step | Aligned | Moved | Bare slot up | Placed context up |
|---|---|---|---|---|
| 0 | 0 of 12 | 0 | 0 of 6 | 0 of 6 |
| 0.00005 | 5 of 12 | 9 | 4 of 6 | 6 of 6 |
| 0.0005 | 6 of 12 | 9 | 4 of 6 | 6 of 6 |
| 0.005 | 7 of 12 | 10 | 4 of 6 | 6 of 6 |
| 0.05 | 2 of 12 | 10 | 0 of 6 | 4 of 6 |

The two bare rows that do not raise the slot are `tahr is gray` and `cuscus is not green`. They are already at 1.000000, and they stay there at every magnitude. Every bare failure that can rise does rise, until the step is 0.05.

| Bare row | 0.00005 | 0.0005 | 0.005 | 0.05 |
|---|---|---|---|---|
| `tenrec is pale` | 0.002845 → 0.004505 | 0.207541 | 0.999271 | 0.000000 |
| `numbat is gray` | 0.000146 → 0.000256 | 0.038298 | 0.309142 | 0.000000 |
| `quokka is not white` | 0.000154 → 0.000180 | 0.000886 | 0.936230 | 0.000000 |
| `qivex is blue` | 0.060531 → 0.071778 | 0.259664 | 0.998823 | 0.000000 |

The placed contexts rise at the three small steps, including the two that the 0.05 step reverses.

| Context | 0.00005 | 0.005 | 0.05 |
|---|---|---|---|
| `sike` | 0.002945 → 0.003621 | 0.996828 | 0.703170 |
| `carr` | 0.000422 → 0.000466 | 0.753311 | 0.000000 |
| `zorp` | 0.010424 → 0.011893 | 0.993521 | 0.000233 |
| `cay` | 0.201768 → 0.219840 | 0.999592 | 0.392254 |

`tenrec is pale at sike` raises the slot at every nonzero step, from 0.000013 to 0.000015, 0.000044, 0.000246, and then 0.296688. That rise is the local direction, not only the large step. At 0.005 the place is 0.996828 and the slot is still 0.000246.

The counts of 6 of 6 include differences below the printed six decimals on rows that are already saturated. `moved` is the count above one millionth. A contrastive arm was not run. A protocol PASS is not a score.

```text
maslow.exe size
```
