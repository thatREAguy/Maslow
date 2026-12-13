# Maslow v0.10.202 — Pick

**Status:** ran on the training machine. That log is the record. The seated file was not rewritten. The locked checkpoint was not overwritten. No copy is installed. This is not a 99.4% result. This is not autonomous learning.

Arm B only. Cap 130. The context-outcome pair was off. Seeds 199, 211, and 223. 4,824 steps. A file every 400 steps. The choice is the dev mean, rules off. A tie takes the later step. Rows 3,775. The dev words were not in the lesson. Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both held after the run.

The dev curve, mean decoder, out of 16:

| Seed | 400 | 800 | 1200 | 1600 | 2000 | 2400 | 2800 | 3200 | 3600 | 4000 | 4400 | 4800 | 4824 | Chosen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 199 | 11 | 10 | 13 | 14 | 13 | 13 | 14 | 14 | 14 | 14 | 14 | 14 | 14 | 4824 |
| 211 | 10 | 14 | 12 | 14 | 14 | 15 | 15 | 15 | 14 | 15 | 15 | 15 | 15 | 4824 |
| 223 | 16 | 14 | 13 | 13 | 15 | 15 | 15 | 15 | 15 | 15 | 15 | 15 | 15 | 400 |

Seeds 199 and 211 tied from mid-training through the last step, so the later-step rule chose 4,824. Chosen and final are the same file. Seed 223 was 16 of 16 at step 400 and never again. The rule chose step 400.

That choice did not carry the suites. Seed 223, rules off:

| Suite | Chosen step 400 | Final step 4824 |
|---|---|---|
| Eight | 7 sum, 6 mean | 7 sum, 7 mean |
| Fresh | 3, 3 | 5, 5 |
| Prior | 7, 7 | 7, 7 |
| Reserved | 6, 7 | 7, 7 |
| Fronted | 2, 3 | 6, 6 |
| Twenty decoder | 2, 2 | 1, 1 |
| Twenty polarity | 7, 6 | 7, 7 |
| Untouched decoder | 5, 5 | 4, 5 |

The dev sixteen can be perfect while fresh is 3 of 8 and fronted is 3 of 6. The selector does not see those suites. A perfect dev score is not a perfect fresh score.

Rules off, the chosen file. Decoder sum, decoder mean, polarity sum, polarity mean.

| Seed | Step | Eight | Fresh | Prior | Reserved | Fronted | Twenty | Untouched |
|---|---|---|---|---|---|---|---|---|
| 199 | 4824 | 8 | 3, 3, 2, 2 | 5 | 7 | 6 | 1, 1 and 5, 5 | 4, 4, 4, 4 |
| 211 | 4824 | 8 | 2, 2, 2, 2 | 7 | 7 | 6 | 1, 1 and 5, 5 | 6, 7 and 6, 7 |
| 223 | 400 | 7, 6 | 3, 3, 3, 3 | 7 | 6, 7 | 2, 3 | 2, 2 and 7, 6 | 5 |

The final step of this run is not the quad arm B file. Quad arm B at seed 223 was fresh mean 8 of 8. This final step is fresh mean 5 of 8. Quad arm B at seed 199 was fresh mean 5 of 8. This final step is 3 of 8. The cause is not assigned.

The refusal and the gate, on the chosen file only. That line is a programmed rule. It is not the choice.

| Seed | Fresh | Reserved | Fronted | Twenty |
|---|---|---|---|---|
| 199 | 3 of 8 | 8 of 8 | 6 of 6 | 5 of 20 |
| 211 | 7 of 8 | 8 of 8 | 6 of 6 | 5 of 20 |
| 223 | 3 of 8 | 8 of 8 | 3 of 6 | 6 of 20 |

On seed 211 the rule moves fresh from 2 of 8 to 7 of 8. That 7 is not the learned read. On seed 223 the rule leaves fresh at 3 and fronted at 3. The last step of that seed, with the rule off, was fronted 6 of 6.

A protocol PASS is not a score. The target was not met.

```text
maslow.exe pick
```
