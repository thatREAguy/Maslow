# Maslow v0.10.236 — Pieces

**Status:** ran on the training machine. That log is the record. This command did not train. Each step was restored. Nothing was written. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both held.

The source of the piece table is the shared read `okapi|puna|is|gray`. The magnitude is `0.01`. The shift is the gradient times that magnitude.

| Piece | Seed 211 context grad | Seed 223 context grad | What else moves |
|---|---|---|---|
| full | 0.000003 | 0.021461 | 211 copula 1.805942. 223 entity 8.044554. 223 outcome 5.310819. |
| verb | 0 | 0 | The whole copula gradient. 211 is 1.805942. 223 is 0.022180. |
| subject | 0 | 0 | Entity only. 211 is 0.706192. 223 is 5.330245. |
| place | 0.000003 | 0.010599 | Context only. 211 loss 0. |
| gate | 0 | 0.010852 | 223 outcome 5.319090. |
| pole | roles absent | roles absent | Polarity only. It does not reach the role rows. |
| empty | roles absent | roles absent | Loss 0. Both sentences have a place, so this term has no target. |
| margin | roles absent | roles absent | Loss 0. |
| pair12 pair13 pair14 overlap | ~0 | small | 223 pair14 outcome shift 0.000674. |

On seed 211 the context word `puna` is already at sum `1.0000` and the slot is `0.0000`. The place term has nothing left to teach.

Slot against the best context word, before any step:

| Sentence | Seed 211 | Seed 223 |
|---|---|---|
| `quokka is not white` | `quokka` above the slot | slot `0.9529` above `quokka` |
| `quokka is not white at carr` | `quokka` above the slot. `carr` is not the winner | `carr` above the slot |
| `tahr is gray at cay` | slot `0.7974` above `cay` `0.0673` | `cay` above the slot |
| `tenrec is pale at sike` | `tenrec` above the slot | `tenrec` above the slot |
| `silt is not white` | slot `1.0000`. This sentence is in the lesson | slot `1.0000`. The read is `white\|\|is not\|white` |

The low and high margin sources were stepped at `0.01` and restored. No source gained the same new both-hit on both seeds.

`mink is pale at auk` is a shared read. Seed 211 gained `tenrec is pale at sike`, `numbat is gray at rinn`, and `tahr is gray at cay`, and broke 0. Seed 223 gained 0 and broke 0. That is one seed.

`quokka is not white at carr` is not a shared read. Seed 223 gained 5 and broke 3. Seed 211 gained 0. The reads disagree, so this is not a shared gain.

`yew is dark at dusk` and `oryx is not dark at zee` moved nothing on either seed.

`silt is not white` was stepped because it was the low context edge on seed 211. It is in the lesson. It gained 0 and broke 0. The two seeds do not read it the same way.

Phase 2 is not closed.

```text
maslow.exe pieces
```
