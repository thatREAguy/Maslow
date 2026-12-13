# Maslow v0.10.205 — Audit

**Status:** ran on the training machine. That log is the record. This command did not train. No checkpoint was written. The seated file was not rewritten. The locked checkpoint was not overwritten. The pick files were not rewritten. The recorded clause-stem file was not rewritten. No copy is installed. This is not a 99.4% result. This is not autonomous learning.

The quad and pick training mismatch stays unresolved.

Arm A is the trained span file, seed 211, step 2000, 124,381 parameters. Arm B is an untrained span file, seed 701, zero steps, the same parameter count. Arm C does not call the network. Arm D is the recorded clause-stem file, hash matched, 122,011 parameters. Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both held after the run.

This is `point_assign_color`, then repair, then fit. It is not `point_none`. The rules-on twenty on that other read stays 5, 5, and 7.

Exact tuples:

| Arm | Eight | Fresh | Prior | Reserved | Fronted | Twenty | Untouched |
|---|---|---|---|---|---|---|---|
| A trained | 8 of 8 | 8 | 8 | 8 | 6 of 6 | 20 of 20 | 12 of 12 |
| B untrained | 8 | 8 | 8 | 8 | 6 | 20 | 12 |
| C no network | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| D recorded file | 8 | 8 | 8 | 8 | 6 | 20 | 12 |

The raw color pointer, before repair:

| Arm | Eight | Fresh | Prior | Reserved | Fronted | Twenty | Untouched |
|---|---|---|---|---|---|---|---|
| A | 8 | 6 | 6 | 6 | 6 | 20 | 10 |
| B | 8 | 6 | 6 | 6 | 6 | 20 | 9 |
| D | 8 | 6 | 6 | 6 | 6 | 20 | 9 |

Repair closes the raw misses. Fit changes 0 rows on every arm. False fields are 0 on A, B, and D. Training changes one untouched raw row, 10 against 9, and the exact score does not change.

Arm C forwards are 0. Exact is 0 of every suite. The counts labeled neural on that arm are empty fields agreeing with an empty gold field. No content field was recovered. Repair on an empty ledger is not sufficient. A forward is required.

The forward does not have to be a trained one. Arm B, at zero steps, matches arm A and arm D on every exact suite, including the twenty at 20 of 20 raw. Forwards are two per sentence: 40 on the twenty, 16 on each eight-sentence suite.

A protocol PASS is not a score. An untrained copy is not a seated reader.

```text
maslow.exe audit
```
