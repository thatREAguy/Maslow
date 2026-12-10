# Maslow v0.10.179 — Settle

**Status:** ran on the published weights, then on the training machine. The two logs match. The seated file was not rewritten. The locked checkpoint was not overwritten. No copy was installed. The documents are fixtures. This is not a 99.4% result. This is not autonomous learning.

The `pin` slow copy is the control and was not rerun. It was 7 of 8, with `yew is dark at dusk` read as `yew||is|dark`. The exclusivity penalty was off in that run. It had been on when `lift` fell to 5 of 8.

Each change below uses the same 1-new-and-7-old batch and one tenth of the learning rate. The second block starts with zero output projections, so an unread two-block copy still matches the one-block reading.

| Arm | Blocks | Steps | Penalty | Snow | Eight | `yew` |
|---|---|---|---|---|---|---|
| Pen | 1 | 60 | on | `snow\|daylight\|is not\|green` | 7 of 8 | `yew\|\|is\|dark` |
| Budget | 1 | 120 | off | `snow\|daylight\|is not\|green` | 7 of 8 | `yew\|\|is\|dark` |
| Both | 1 | 120 | on | `snow\|daylight\|is not\|green` | 7 of 8 | `yew\|\|is\|dark` |
| Deep, unread | 2 | 0 | off | `snow\|during\|is not\|green` | 8 of 8 | `yew\|dusk\|is\|dark` |
| Layer | 2 | 60 | off | `snow\|daylight\|is not\|green` | 7 of 8 | `yew\|\|is\|dark` |
| Stack | 2 | 120 | on | `snow\|daylight\|is not\|green` | 7 of 8 | `yew\|\|is\|dark` |

The two-block copy is 122,011 parameters. Turning the penalty back on does not restore `dusk`. Doubling the steps does not restore `dusk`. A second block does not restore `dusk` once the same lesson runs. The unread second block still has `dusk`. The lesson that moves the pointer to `daylight` is what drops it.

```text
maslow.exe settle
```
