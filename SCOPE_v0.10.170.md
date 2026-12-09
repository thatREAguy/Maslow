# Maslow v0.10.170 — Cascade

**Status:** ran on the published weights, then on the training machine. The two logs match. Nothing was trained. `serve` was not changed. `areas` was not changed. `route` was not changed. The 32-byte window was not raised. The three checkpoint files were not rewritten. Step 4 is not this command. This is not a 99.4% result. This is not autonomous learning.

A sentence inside 32 bytes opens the seated reader. A miss opens the clause-and-stem file. A sentence past 32 bytes opens neither. The proposal is not asserted. Two documents make one sample `consistent`. One contradiction empties it. The legacy `appears` rule is not called.

| Check | Result |
|---|---|
| Structural queries | 60 of 60. Forwards 0. Neither file opened. |
| Unknowns | The second area opened 0 times. |
| Inside the window | 14. Seated hit 0 of 14. Second area 14 of 14. Asserted false. |
| Past the window | 6. Both readers closed. |
| Sample before documents | `sky|day|is|blue` did not stand. |
| Two documents | `consistent`. A copy did not count. |
| One contradiction | Emptied. Recall forwards 0. |
| Seated SHA-256 | `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30` |
| Clause-and-stem SHA-256 | `306635289adfa508ccbfda0880c3575f498aa6113d18264572c6b13ea71abfe6` |
| Locked SHA-256 | `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942` |

The 14 matches are the existing clause-and-stem path. The `serve` line stays 0 of 20. The areas line stays 20 of 20. The paraphrase benchmark stays open because six sentences never reach a reader and the window was not changed. The 32-byte boundary stays. It is not raised to improve that benchmark. A later change follows the locked roadmap.

```text
maslow.exe cascade
```
