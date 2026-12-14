# Maslow v0.10.231 — Panel

**Status:** ran on the training machine. That log is the record. This command did not train. Nothing was written. PEAK stays seated. Phase 2 is not closed. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both held. The unseated file hashes match `origin`. Seed 211 `13b9ac6a91332e5060642cd78042ac2f7b45733049f6753c66ce46c1b7c1a9f9`. Seed 223 `54628452a37ad6445daf2fc280aaa18b1d252341411a8b686e82b1b1be5999fd`.

Three sentences are in the lesson. The mark is not the admission rule. `silt is not white`. `chert is gray`. `basalt is not black`.

The okapi pair is grouped on both seeds. Both reads are `okapi|puna|is|gray`, and that matches the bank. `night makes the sky dark` and `the sky looks dark at night` also have the same read on both seeds, `sky|night||dark`. The rule does not group them because the relation is empty. That is the word check, not a second admitted fact.

The false admissions reproduce, and none are shared.

| Seed | Grouped control | Read |
|---|---|---|
| 211 | `numbat is gray` / `numbat is gray at rinn` | `numbat\|numbat\|is\|gray` |
| 211 | `tahr is gray` / `tahr is gray at cay` | `tahr\|\|is\|gray` |
| 211 | `tenrec is pale` / `tenrec is pale at sike` | `tenrec\|tenrec\|is\|pale` |
| 211 | `quokka is not white` / `quokka is not white at carr` | `quokka\|quokka\|is not\|white` |
| 223 | `silt` / `tapir` / `zebu` `is not white` | `white\|\|is not\|white` |

Seed 211 does not group the `white` triple. On that seed, `silt`, `tapir`, and `zebu` each keep their own subject. Seed 223 does not group the four place-drop pairs. `tapir is not white` and `zebu is not white` are not lesson sentences, and seed 223 still reads both as `white`. The `silt` lesson mark does not explain that pair.

`during scaw the nard is gray` and `during scaw the nard is not gray` are not grouped. On seed 211 both reads match the bank. On seed 223 the contexts are `during` and `gray`.

The missed probe is unchanged. Seed 211 reads `bintur is not dark at fjeld` as `bintur|bintur|is not|dark`. Conflict is false. It was not repaired. Seed 223 reads `bintur|fjeld|is not|dark`. Conflict is true. Nothing was written.

Shared false admissions are 0. No update was taken.

```text
maslow.exe panel
```
