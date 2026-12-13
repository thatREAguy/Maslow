# Maslow v0.10.206 — Raw

**Status:** ran on the training machine. That log is the record. This command did not train. No checkpoint was written. The seated file was not rewritten. The locked checkpoint was not overwritten. The pick files were not rewritten. No copy is installed. This is not a 99.4% result. This is not autonomous learning.

Seventy suite sentences. Split 0. The clause splitter did not run on these rows. Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both held after the run.

The color pointer missed the same eight sentences on the trained file and on the untrained file. Each one is `<noun> is not <color> at <place>`. The raw ledger is `<place>|<noun>|is not|<color>`. Repair swaps the place and the noun, because the entity slot holds the object of `at`. The repaired ledger is the gold ledger.

| Suite | Sentence |
|---|---|
| Fresh | `quokka is not white at carr` |
| Fresh | `cuscus is not green at kame` |
| Prior | `zebu is not white at bog` |
| Prior | `oryx is not dark at zee` |
| Reserved | `quoll is not blue at jebel` |
| Reserved | `civet is not green at kavir` |
| Untouched | `quagga is not blue at karst` |
| Untouched | `paca is not green at selva` |

The positive `at` rows were not in this list. The pointer already had those. Training did not remove these eight misses. The swap did.

`audit` counted 3 repair changes on the untrained untouched suite. This log prints 2. The cause is not assigned.

The span line is `point_none`, mean pooling, repair not applied.

| Arm | Eight | Fresh | Prior | Reserved | Fronted | Twenty | Untouched |
|---|---|---|---|---|---|---|---|
| A trained, seed 211, step 2000 | 8 of 8 | 2 of 8 | 7 of 8 | 7 of 8 | 6 of 6 | 1 of 20 | 6 of 12 |
| B untrained, seed 701, zero steps | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

The untrained span pointer scores 0 of 70. The trained span pointer does not. That is the readout the 124,381 parameters changed. The color-pointer repairs above are not that readout. The twenty on this line is 1 of 20.

A protocol PASS is not a score.

```text
maslow.exe raw
```
