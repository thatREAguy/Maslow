# Maslow v0.10.31 — Candidate suites

**Status:** scored, not promoted. The v0.10.30 field score remains the control. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. No candidate is promoted. This is not a 99.4% result.

The control command is still `maslow.exe fieldscore`. These commands wrote side files and did not replace that control.

| Command | Variable | Held fixed |
|---|---|---|
| `exposure` | 15 added sentences, mixed with the original 36, for 20 steps | 70,235 parameters, 32-byte window, structural system |
| `window` | The same sentences and the same 20 steps, with a 64-byte window | 70,235 parameters, structural system. Positions past 32 reuse the last position. No new weights. |
| `capacity` | Nothing is trained | Opens only as a report. A larger model is not constructed. |

The added sentences are not the 20 scored paraphrases. They are new strings in the same pattern family. Two of them are longer than 32 bytes. Admission stays at 0.90 and still does not see the answer. A higher count is not a promotion.

## Measured on the training machine

Both candidates started from the locked checkpoint and ran 20 steps. The source file was unchanged. `capacity` stayed closed.

| Check | Control | Exposure, window 32 | Window, 64 bytes |
|---|---|---|---|
| Entity | 19/20 | 19/20 | 19/20 |
| Context | 9/20 | 20/20 | 20/20 |
| Relation | 6/20 | 8/20 | 8/20 |
| Outcome | 10/20 | 11/20 | 11/20 |
| Exact | 1/20 | 3/20 | 3/20 |
| Admitted | 3 | 0 | 0 |
| False admissions | 3 | 0 | 0 |
| Parameters | 70235 | 70235 | 70235 |

The totals for the 64-byte window match the 32-byte exposure run. A few individual predictions differ. The extra bytes did not raise a field total. Context is the field that moved. Relation and outcome did not. The three exact readings were withheld because none reached 0.90. The control's one exact reading was not one of those three. Zero false admissions is the threshold withholding every reading, not a proof that the confident readings are the correct ones.

Twenty steps is a probe. It is not a new reader, and it is not a reason to add parameters. The 24 missing questions were not part of this run.

The next live command is `polarity`. It continues from `maslow_v1030b_exposure.safetensors` for 20 steps on 12 assertion and negation pairs. The window stays 32. The parameter count stays 70,235. It does not open the leading checkpoint.

## Polarity, measured

The exposure file was unchanged. The leading checkpoint was not opened.

| Check | Exposure | Polarity |
|---|---|---|
| Entity | 19/20 | 17/20 |
| Context | 20/20 | 19/20 |
| Relation | 8/20 | 7/20 |
| Outcome | 11/20 | 11/20 |
| Exact | 3/20 | 4/20 |
| Admitted | 0 | 0 |
| False admissions | 0 | 0 |
| Parameters | 70235 | 70235 |

The extra exact reading is a negation. The assertion that had been exact, `grass looks green during the day`, became `is not`. Relation went down. Context and entity each lost a point. One wrong reading reached 0.935 and was still withheld, because its outcome was `none` and an empty outcome is not a mapped fact. The pairs taught negation strongly enough to damage the exposure result. This is not a promotion.

## Next, not scored

Two continuations start from the exposure file. They do not open the leading checkpoint, and they do not include each other's change.

| Command | The only change |
|---|---|
| `replay` | The 15 exposure sentences are trained again with the 12 polarity sentences. The operation pointer is not added. |
| `cue` | The same 12 polarity sentences as the polarity run. Role 0 is pointed at `not`, or at `is` when `not` is absent. The 15 exposure sentences are not added. |

`pointer_nll` still supervises entity, context, and outcome only. `pointer_cue` is the existing operation pointer, and the polarity run did not call it. Both commands stay at 70,235 parameters and 32 bytes.


