# Maslow v0.10.31 — Candidate suites

**Status:** suites built, not scored. The v0.10.30 field score remains the control. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. No candidate is promoted. This is not a 99.4% result.

The control command is still `maslow.exe fieldscore`. These commands write a side file and do not replace that control.

| Command | Variable | Held fixed |
|---|---|---|
| `exposure` | 15 added sentences, mixed with the original 36, for 20 steps | 70,235 parameters, 32-byte window, structural system |
| `window` | The same sentences and the same 20 steps, with a 64-byte window | 70,235 parameters, structural system. Positions past 32 reuse the last position. No new weights. |
| `capacity` | Nothing is trained | Opens only as a report. A larger model is not constructed. |

The added sentences are not the 20 scored paraphrases. Two of them are longer than 32 bytes, so the window run can see a cue the exposure run cuts off. Admission stays at 0.90 and still does not see the answer. A higher count is not a promotion.

The 24 missing questions remain outside these suites.
