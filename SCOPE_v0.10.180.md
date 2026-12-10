# Maslow v0.10.180 — Brace

**Status:** ran on the published weights, then on the training machine. The two logs match. The seated file was not rewritten. The locked checkpoint was not overwritten. No copy was installed. The documents are fixtures. This is not a 99.4% result. This is not autonomous learning.

The batch is not 7 to 1. The new sentence is in all 60 steps. Each old sentence is in 52 or 53. Five of the eight have an empty context. Three have a place: `noon`, `dusk`, `noon`. `noon` held on every `settle` arm. `dusk` did not. A short place after `at` is not the split.

The old decoder is the score. On `yew is dark at dusk` the winning word stays `dusk`. The empty class is what beats it.

| Arm | Snow, old decoder | Eight | What the gap says |
|---|---|---|---|
| Hard. The seven worst old rows, so `yew` is in all 60 steps. | `snow\|daylight\|is not\|green` | 7 of 8 | `dusk` mean 0.1350, absent 0.4449. `noon` stays above absent. |
| Gate. No absent-class term. A presence logit is added. 72,348 parameters. | `snow\|daylight\|is not\|green` | 7 of 8 | The miss moves. `yew\|dusk\|is\|dark`, and `dusk` mean 0.2311 beats absent 0.0455. `basalt is not black` becomes `basalt\|black\|is not\|black`. |
| Gate, new decision | `snow\|\|is not\|green` | 6 of 8 | Presence logit: `yew` 0.3112, `fern` -0.0090, `thorn` -0.3010. `noon` is erased. |
| Anchor. Old rows pulled toward the seated reader. | Sum `daylight`. Mean `during`. | 7 of 8 | `dusk` mean 0.1177, absent 0.5142. `noon` holds. |

Keeping `yew` in every step does not lift `dusk` over the empty class. Removing that class restores `dusk` and gives the empty context on `basalt is not black` back to `black`. The new presence decision does not mark `noon`. Nothing was installed.

```text
maslow.exe brace
```
