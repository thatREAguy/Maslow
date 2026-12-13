# Maslow v0.10.214 — Move

**Status:** ran on the training machine. That log is the record. This command did not train. Each step was restored. No checkpoint was written. The seated file was not rewritten. The locked checkpoint was not overwritten. The pick files were not rewritten. No copy is installed. This is not a 99.4% result. This is not autonomous learning.

Seed 211, step 2000, 124,381 parameters. Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both held. The in-memory slot on `tenrec is pale` was 0.002845 after the probes. The steps 0.0005 and 0.005 are not a training setting.

The counts are mean tuples. Sum is not the same read.

| Source | Step | Direct | Related | Unfamiliar | Kept broken |
|---|---|---|---|---|---|
| `tenrec is pale` | 0.0005 | 0 → 1 | 0 → 1 | 0 → 0 | 0 |
| `tenrec is pale` | 0.005 | 0 → 1 | 0 → 1 | 0 → 0 | 1 |
| `tenrec is pale at sike` | 0.0005 | 0 → 0 | 0 → 1 | 0 → 0 | 0 |
| `tenrec is pale at sike` | 0.005 | 0 → 1 | 0 → 2 | 0 → 0 | 0 |

On the direct bare correction, entity, relation, and outcome were already `tenrec`, `is`, and `pale`. The step changes the context. At 0.0005 the mean becomes `tenrec||is|pale` and the sum stays `tenrec|tenrec|is|pale`, because the tenrec mass is still 0.792 against a slot of 0.208. At 0.005 both reads match, and the tenrec mass is 0.

`numbat is pale` takes the empty context from either source. At 0.0005 the placed source fixes the mean and not the sum. At 0.005 both reads match. That sentence was not the supervised row.

`tenrec is pale at sike` is not fixed by supervising the bare row. At 0.0005 `sike` moves from 0.002945 to 0.007741. At 0.005 the context mass goes to `is` at 0.661714, the slot is 0.327657, and `sike` is 0.000184. The mean tuple becomes `tenrec|is|is|pale`. Supervising the placed row at 0.005 does fix it, on both reads: `tenrec|sike|is|pale`, with `sike` at 0.996828. That same placed step also fixes the bare `tenrec is pale` tuple.

`qivex is blue at zorp` does not match. Before any step the mean is `qivex|qivex||blue`. The relation is already empty. After the bare step of 0.005 it becomes `qivex|||qivex`. The outcome `blue` is lost, and the slot is 0.957870. After the placed step of 0.005 the context does move: `zorp` goes from 0.010424 to 0.960095, and the mean is `qivex|zorp||blue`. The relation is still empty, so the tuple misses.

`tahr is gray` stays `tahr||is|gray` at every step. The bare step of 0.005 lowers its slot from 1 to 0.941461 and puts 0.058539 on `is`. The tuple still holds. `fern is green at noon` holds except after the bare step of 0.005. `noon` falls from 0.999992 to 0.356458, `is` rises to 0.639931, and the mean becomes `fern|is|is|green`. That is the one kept break. The placed step of 0.005 leaves `fern` in place.

A contrastive arm was not run. A protocol PASS is not a score.

```text
maslow.exe move
```
