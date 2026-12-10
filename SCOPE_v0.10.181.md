# Maslow v0.10.181 — Prime

**Status:** ran on the published weights, then on the training machine. The two logs match. The seated file was not rewritten. The locked checkpoint was not overwritten. No copy was installed. The documents are fixtures. This is not a 99.4% result. This is not autonomous learning.

The presence head starts at zero. It is not random. Twenty steps at the full rate, with the backbone detached, are scored before the joint update.

| Arm | After the warm, before the joint update | Old decoder | New decision |
|---|---|---|---|
| Warm. No penalty. | `fern` 0.3737. `yew` 0.8634. `snow` 0.5978. `thorn` -0.3043. `basalt` -0.0450. | 7 of 8. `snow\|daylight\|is not\|green`. Miss `basalt\|black\|is not\|black`. `dusk` mean 0.2285 beats absent 0.0509. | 7 of 8. Miss `thorn`. Presence `thorn` -0.0600. |
| Apart. Penalty on. Not warmed. | not warmed. | 7 of 8. Same `basalt` miss. `black` mean 0.1672, absent 0.0687. | 6 of 8. Misses `fern` and `thorn`. |
| Both. | Same warm line as Warm. `thorn` stays negative. | 7 of 8. Same `basalt` miss. | 7 of 8. Miss `thorn`. Presence `thorn` -0.0602. |

The warm start does not mark every placed sentence. `thorn is not blue at noon` stays negative. The exclusivity penalty does not stop `black` from winning the empty context on `basalt is not black`. Nothing was installed.

```text
maslow.exe prime
```
