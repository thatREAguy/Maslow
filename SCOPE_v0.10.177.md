# Maslow v0.10.177 — Lift

**Status:** ran on the published weights, then on the training machine. The two logs match. The seated file was not rewritten. The locked checkpoint was not overwritten. The copy was not installed. The block count stayed 1. No unlabeled corpus was trained. No part-of-speech mask was applied. The documents are fixtures. This is not a 99.4% result. This is not autonomous learning.

The 32-byte window was the ceiling that hid the last byte of `snow is not green during daylight`. The copy keeps the seated weights, grows only the position table from 32 rows to 64, and sets the new rows to zero. That is 2,048 parameters. The copy has 72,283 parameters.

| Reading | Fields |
|---|---|
| Seen, before any replay step | `snow\|during\|is not\|green` on both poolings. The eight stayed 8 of 8 and 8 of 8. |
| Ledger, two documents | `snow\|day\|is not\|green`, standing consistent. The sentence was not in either document. The claim was supplied. |
| After 60 replay steps | `snow\|daylight\|is not\|green`. The alias makes the ledger key `snow\|day\|is not\|green`. That matches the corroborated tuple. The eight fell to 5 of 8 and 5 of 8. |

The span target was the word `daylight`, because `ledger_alias("daylight")` is `day`. The pointer was shown that span. The exclusivity penalty was on during those steps. It was not separated from the span target, so it is not evidence that the penalty found the slot by itself.

What was not built:

- A contrastive or masked-span run over unlabeled text. Pairing `daylight` with `day` in a loss would be the alias table.
- A second block, a recurrent state, or a 128-byte table.
- Removal of the evidence gate. One document was not enough. The surface sentence was not stored as the fact.

```text
maslow.exe lift
```
