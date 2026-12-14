# Maslow v0.10.225 — Minus

**Status:** ran on the training machine. That log is the record. This command did not train. Each step was restored. Nothing was written. PEAK stays seated. The gate was not removed from `loss_sign`. The candidate gate is unchanged. Phase 1 is not closed. This is not a 99.4% result. This is not autonomous learning.

Seed 223 at step 1600. Source `numbat is gray at rinn`. Step 0.002. Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Digest `6b93482b2e1af12afd7a64f81417d52479f2bbeb220fb90f4c1d7cdd46a9207d`. Eight scored sentences are in the lesson. The source is not.

The baseline has 31 both-hits of 70. All 8 lesson rows hold. 27 rows read `is not`. The source is `gray|rinn||gray` on the mean and the sum. Its polarity logit is 6.604438.

| Arm | Loss | Both | Flips | Lesson held | Broken |
|---|---:|---|---:|---|---:|
| zero | not taken | 31 of 70 | 0 | 8 of 8 | 0 |
| full | 46.415222 | 31 -> 22 | 19 | 5 of 8 | 12 |
| gate | 22.836515 | 31 -> 21 | 19 | 5 of 8 | 12 |
| rest | 23.578707 | 31 -> 33 | 0 | 8 of 8 | 0 |
| pair14 | 1.626114 | 31 -> 31 | 0 | 8 of 8 | 0 |

`46.415222 - 22.836515 = 23.578707`. The rest loss is that difference. `31 + 2 - 12 + 1 = 22` on the full arm because the source itself becomes a both-hit and is not in the gained count. The gate arm does not make the source a both-hit: `31 + 2 - 12 = 21`.

The decoded relation is the operation word. It is not the polarity logit. On the full arm the mean relation changes from `is not` to `is` on 19 rows, while the polarity logit rises on 1 of those 27 rows and the mean change is -1.202524. `thorn is not blue at noon` goes from -6.481839 to -6.737719 and still prints `is`. The same direction holds on the gate arm. The collapse is the operation pointer leaving `not`. It is not the polarity head turning affirmative.

The gate piece is necessary for this collapse. The rest arm flips none, breaks none, and holds all 8 lesson rows. It gains `quokka is not white` and `quokka is not white at carr`. The full arm flips both of those instead of gaining them. The rest source is `gray|rinn|is|gray` on the mean and `numbat|rinn||gray` on the sum. It is not the gold tuple.

`pair14` breaks nothing and flips nothing. The source mean becomes `gray|rinn|is|gray`. The sum stays `gray|rinn||gray`. That is not source recovery. Nine of 27 negation logits rise. The mean change is -0.031932.

The full and gate breaks are the same 12 rows. `mink is pale at auk` is a both-hit break without a relation flip: the full arm reads `auk`, and the gate arm reads `pale`. `oryx is not dark` and `oryx is not dark at zee` lose the mean only. Their sums stay `is not`. Three lesson rows break on the full and gate arms: `thorn is not blue at noon`, `basalt is not black`, and `lichen is not yellow`. `silt is not white` holds.

This is one restored step on one seed. It does not close phase 1. It does not authorize removing the gate.

```text
maslow.exe minus
```
