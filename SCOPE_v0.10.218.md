# Maslow v0.10.218 — Rest

**Status:** ran on the training machine. That log is the record. This command did not train. Each step was restored. No checkpoint was written. The seated file was not rewritten. The locked checkpoint was not overwritten. The pick files were not rewritten. No copy is installed. This is not a 99.4% result. This is not autonomous learning.

The source `quokka is not white` is not in the transfer count. The transfer set is 69. The sealed sentences were not in the lesson. The lesson-count lines are not scores. A programmed rule was not applied. Restoration is the parameter hash.

| Seed | Digest | Step | Transfer | Gained | Broken | Sealed |
|---|---|---|---|---|---|---|
| 199 | `5c2e9f07957dc08696976e12ead5e7445a2c12704c722fc41413f0f211b02c44` | 0.0005 | 34 → 34 of 69 | 0 | 0 | 2 → 2 of 4 |
| 199 | same | 0.005 | 34 → 31 of 69 | 0 | 3 | 2 → 2 of 4 |
| 211 | `2c0429cd3de1d847ae644a5a50ef8dc9dea2146cf2d5bfd70f17f49fbc24ac56` | 0.0005 | 37 → 38 of 69 | 1 | 0 | 3 → 3 of 4 |
| 211 | same | 0.005 | 37 → 43 of 69 | 8 | 2 | 3 → 4 of 4 |
| 223 | `6b93482b2e1af12afd7a64f81417d52479f2bbeb220fb90f4c1d7cdd46a9207d` | 0.0005 | 31 → 32 of 69 | 1 | 0 | 3 → 3 of 4 |
| 223 | same | 0.005 | 31 → 33 of 69 | 5 | 3 | 3 → 3 of 4 |

Every digest matched after the step. Polarity lost is 0 on every arm.

The step of 0.0005 does not repeat a named transfer. Seed 199 does not move. Seeds 211 and 223 each gain one suite row. Those rows were not printed. They are not known to be the same row. Nothing breaks.

The step of 0.005 is not the same on two seeds. Seed 199 gains 0 and breaks 3. Seed 211 gains 8 and breaks 2. `37 + 8 - 2 = 43`. That 8 is `once`'s 9 after removing the source, which this command does not count. The source itself goes from `quokka|quokka|is not|white` to `quokka||is not|white`. Seed 223 gains 5 and breaks 3. `31 + 5 - 3 = 33`. Its source goes from `is||is not|white` to `quokka||is not|white`.

The printed breaks:

| Seed | Sentence | What moved |
|---|---|---|
| 199 | `civet is not green at kavir` | context `kavir` → empty |
| 199 | `during scaw the nard is gray` | context `scaw` → `gray` |
| 199 | `grass is not blue during the day` | outcome `blue` → `the` |
| 211 | `mink is pale at auk` | context `auk` → empty |
| 211 | `grass is not blue during the day` | context `day` → `the` |
| 223 | `mink is pale at auk` | entity. Context, outcome, and polarity still match. The new entity was not printed. |
| 223 | `during venn the oboe is dark` | entity. Context, outcome, and polarity still match. The new entity was not printed. |
| 223 | `during clee the opal is gray` | context `clee` → empty |

On seed 199 the grass row keeps `day` and loses `blue`. On seed 211 the same row keeps `blue` and loses `day`.

The sealed set was mostly already correct: 2 of 4 on seed 199 and 3 of 4 on seeds 211 and 223, before any step. The only sealed gain is seed 211 at 0.005, `pith is not blue at cloy`, from `pith|pith|is not|blue` to `pith|cloy|is not|blue`. The other two seeds do not gain a sealed row.

A protocol PASS is not a score.

```text
maslow.exe rest
```
