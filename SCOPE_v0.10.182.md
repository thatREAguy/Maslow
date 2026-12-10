# Maslow v0.10.182 — Climb

**Status:** ran on the published weights, then on the training machine. The two logs match. The seated file was not rewritten. The locked checkpoint was not overwritten. No copy was installed. The documents are fixtures. This is not a 99.4% result. This is not autonomous learning.

The presence head starts at zero. The warm lesson is these same nine sentences. The old decoder is the score.

| Warm step | `thorn` | `basalt` |
|---|---|---|
| 10 | -0.4388 | -0.2036 |
| 20 | -0.3043 | -0.0450 |
| 40 | 0.2158 | 0.0684 |

At step 40 both are positive. A longer warm does not leave `basalt` negative.

| Arm | Old decoder | Presence decision | Sum, threshold zero, not fit |
|---|---|---|---|
| 20 warm steps, then 60 | 7 of 8. Miss `basalt\|black\|is not\|black`. | 7 of 8. Miss `thorn`. | 7 of 8. `basalt` combined 0.0379, so the sum marks `black`. `thorn` combined 0.1811. |
| 40 warm steps, then 60 | 7 of 8. Same `basalt` miss. | 8 of 8. `thorn` 0.3619. `basalt` -0.3144. `snow\|daylight\|is not\|green`. | 8 of 8 on the same nine. |

The 8 of 8 is the presence decision on the sentences the warm head was trained on. It is not the old decoder. Nothing was installed.

```text
maslow.exe climb
```
