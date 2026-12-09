# Maslow v0.10.174 — Mask

**Status:** ran on the published weights, then on the training machine. The two logs match. Nothing was trained. The seated file was not rewritten. The locked checkpoint was not overwritten. The byte reader was not replaced. The window stayed 32 bytes. The second area was not opened. `serve` was not this command. Scale was not run. This is not a 99.4% result. This is not autonomous learning.

The three proposals were measured beside the seated decoder. None of them became the decoder.

| Proposal | What ran | Result |
|---|---|---|
| Class tags | A trace. Not an input to the reader. | `daylight` and `sky` are both `other`. The tags do not separate the entity from the context. |
| Operation mask | A side rule. The operation word must be `is` or `not`. Entity, context, and outcome stay the neural words. | The eight stayed 8 of 8 and 8 of 8. The mask changed none of them. The withheld sum moved from `during\|sky\|\|blue` to `during\|sky\|is\|blue`. The entity stayed `during`. That is not `sky\|daylight\|is\|blue` and not `sky\|day\|is\|blue`. |
| Clause split | Split on `while`, `and`, `though`, and a comma. Pieces were not stitched. | 1 of 6 split. 5 of 6 have no such break and stayed refused. The two pieces of `the sky looks blue while the day lasts` were `the\|\|\|looks` and `the\|\|\|lasts`. |

A class-id reader was not built. It would replace the byte input and the 70,235-parameter count. An operation mask does not repair the eight, because those operations are already `is` or `not`. It also does not repair the withheld entity. A conjunction split does not cover a single clause that is already past 32 bytes.

```text
maslow.exe mask
```
