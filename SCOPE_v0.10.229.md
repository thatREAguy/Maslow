# Maslow v0.10.229 — Admit

**Status:** ran on the training machine. That log is the record. This command did not train. Nothing was written. PEAK stays seated. Phase 2 is not closed. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both held. The unseated file hashes match `origin`. Seed 211 `13b9ac6a91332e5060642cd78042ac2f7b45733049f6753c66ce46c1b7c1a9f9`. Seed 223 `54628452a37ad6445daf2fc280aaa18b1d252341411a8b686e82b1b1be5999fd`. Both-hits stay 39 of 70 and 34 of 70.

The stored read `bintur|fjeld|is|dark` is derived. Its pick group is 0 on both seeds. It is not admitted by itself.

One pair is shared, on the pick files, before the gold step. Both reads are `okapi|puna|is|gray` for `during puna the okapi is gray` and `okapi is gray at puna`. That tuple matches the bank for both sentences. The match is a score. The bank was not the admission rule. No update was taken from the pair.

The other admissions are not shared, and they are collapsed reads.

| Seed | Agreed tuple | What collapsed |
|---|---|---|
| 211 | `numbat\|numbat\|is\|gray` | `numbat is gray at rinn` lost `rinn` |
| 211 | `quokka\|quokka\|is not\|white` | `quokka is not white at carr` lost `carr` |
| 211 | `tahr\|\|is\|gray` | `tahr is gray at cay` lost `cay` |
| 211 | `tenrec\|tenrec\|is\|pale` | `tenrec is pale at sike` lost `sike` |
| 223 | `white\|\|is not\|white` | `silt`, `tapir`, and `zebu` were read as `white` |

Seed 211 refused `snow|daylight|is not|green` because `the daylight snow is white` has the same entity and context on both reads and a different relation or outcome. The command does not print that sentence's tuple.

The missed probe remains a failure. Seed 211 reads `bintur is not dark at fjeld` as `bintur|bintur|is not|dark`. Conflict is false. It was not repaired. Seed 223 reads that probe as `bintur|fjeld|is not|dark`, and conflict is true. Nothing was written.

```text
maslow.exe admit
```
