# Maslow v0.10.167 — Areas

**Status:** ran on the published weights, then on the training machine. The two logs match. Nothing was trained. The seated file was not replaced. The locked checkpoint was not overwritten. The clause-and-stem file was not rewritten. Structural queries opened neither file. A paraphrase miss opened the second file. The second file's 20 of 20 is the existing clause-and-stem path. It is not a new result. The paraphrase benchmark stays open. Step 4 is not this command. This is not a 99.4% result. This is not autonomous learning.

`route` stays the v0.10.28 command. `areas` does not call it. The seated file is opened with its own layout. The second file is opened with the layout its weights describe, which is the long clause-and-stem file.

| File | SHA-256 | Role |
|---|---|---|
| Seated `maslow_v01119_own.safetensors` | `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30` | First area. Mean of `point_split`. |
| `maslow_v01110_route.safetensors` | `306635289adfa508ccbfda0880c3575f498aa6113d18264572c6b13ea71abfe6` | Second area. Clause and stem. Opened only after a seated miss. |
| Locked checkpoint | `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942` | Not scored. Not overwritten. |

The sixty structural queries matched 60 of 60. Structural forwards were 0. The second area opened 0 times on those queries, and 0 times on the twenty unknowns. The seated file hit 0 of 20 paraphrases. The second area then opened 20 times and hit 20 of 20. Seated forwards were 40. Second forwards were 40. Both hashes held after the read and after reload. Reload opened neither file.

```text
maslow.exe areas
```
