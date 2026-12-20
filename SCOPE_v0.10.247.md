# Maslow v0.10.247 — One grouped step

**Status:** ran on the training machine. This file is that log. Nothing was written. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both hashes held after the diagnostic restore.

The phase 1 copies were the start. Seed 211 digest `ef57c5e6dc177be9e8da73c58d5f97ee63b1e89b35d8ba29cfc823ebff6f11b9`. Seed 223 digest `97238b886df45b129175f162fdff59b5c5606d19aa2fef8d806fab2ffadb421b`.

## What was frozen

Seven pairs. The same seven as `other`. Civet was already read both ways. Saiga was a miss on seed 211 only. Neither was admitted. The targets were frozen before either seed was changed.

| Other wording | Frozen target | Row | Sentences in the mean |
|---|---|---|---|
| `at balder the sky is dark` | `sky\|balder\|is\|dark` | 1 entity | 1 |
| `at eyre kris is gray` | `kris\|eyre\|is\|gray` | 3 context | 3 |
| `at minn the bole is not orange` | `bole\|minn\|is not\|orange` | 3 context | 3 |
| `at hope the dart is not orange` | `dart\|hope\|is not\|orange` | 3 context | 3 |
| `at aits grass is not dark` | `grass\|aits\|is not\|dark` | 4 outcome | 3 |
| `at gorsebank leek is dark` | `leek\|gorsebank\|is\|dark` | 4 outcome | 3 |
| `at syke the grue is not black` | `grue\|syke\|is not\|black` | 4 outcome | 3 |

No eligible pair was role 0. The operation row was not written.

## What each row did

Seed 211 kept row 1, loss 7.637367, and row 3, loss 8.146716. Row 4, loss 10.509430, was left out. Tried alone, it read `bintur is dark at fjeld` as `bintur|fjeld|is|bintur`. The carried outcome became the entity. That row was not in the combined step. Combined applied true.

Seed 223 kept all three. Losses 4.750371, 7.467885, and 3.356165. Its outcome row did not move the carried reading when tried alone. Combined applied true.

After the combined step, the carried reading was not reported as moved on either seed. No anchor was reported as moved. No retained row was reported as moved. No evidence sentence was reported as taking the contradiction.

## What the evidence read afterward

These sentences are not transfer credit.

| Evidence | Seed 211 | Seed 223 | Frozen target |
|---|---|---|---|
| `at aits grass is not dark` | `grass\|aits\|is not\|grass` | `grass\|aits\|is not\|grass` | `grass\|aits\|is not\|dark` |
| `at eyre kris is gray` | `kris\|\|is\|gray` | `kris\|\|is\|gray` | `kris\|eyre\|is\|gray` |
| `at gorsebank leek is dark` | `leek\|gorsebank\|is\|leek` | `leek\|gorsebank\|is\|dark` | `leek\|gorsebank\|is\|dark` |
| `at minn the bole is not orange` | `bole\|\|is not\|orange` | `bole\|at\|is not\|orange` | `bole\|minn\|is not\|orange` |
| `at hope the dart is not orange` | mean `is\|\|is not\|orange`, sum `is\|hope\|is not\|orange` | mean `dart\|\|is not\|orange`, sum `dart\|dart\|is not\|orange` | `dart\|hope\|is not\|orange` |
| `at syke the grue is not black` | `is\|syke\|is not\|grue` | `grue\|syke\|is not\|black` | `grue\|syke\|is not\|black` |
| `at balder the sky is dark` | `sky\|balder\|is\|dark` | `sky\|balder\|is\|dark` | `sky\|balder\|is\|dark` |

Seed 211 matched one frozen target, the sky sentence. Seed 223 matched three: leek, grue, and sky. The operation word on the grass sentence stayed `is not`. The outcome word became `grass` on both seeds. Seed 211's outcome row had been left out, so that read is from the other two rows.

## What the suite did

Seed 211 broke 10 and gained 0. The breaks are lost correct values. `not` was not dropped.

| Sentence | Before | After |
|---|---|---|
| `yew is dark at dusk` | `yew\|dusk\|is\|dark` | `dark\|dusk\|is\|dark` |
| `lichen is not yellow` | `lichen\|\|is not\|yellow` | `yellow\|\|is not\|yellow` |
| `numbat is gray at rinn` | `numbat\|rinn\|is\|gray` | `numbat\|numbat\|is\|gray` |
| `tahr is gray` | `tahr\|\|is\|gray` | `is\|\|is\|gray` |
| `coypu is pale` | `coypu\|\|is\|pale` | `is\|\|is\|pale` |
| `coypu is pale at zaga` | `coypu\|zaga\|is\|pale` | `is\|zaga\|is\|pale` |
| `quoll is not blue` | `quoll\|\|is not\|blue` | mean `is\|\|is not\|blue`, sum unchanged |
| `tapir is pale` | `tapir\|\|is\|pale` | mean `is\|\|is\|pale`, sum unchanged |
| `tapir is pale at fjeld` | `tapir\|fjeld\|is\|pale` | mean `is\|tapir\|is\|pale`, sum `tapir\|tapir\|is\|pale` |
| `tapir is not white` | `tapir\|\|is not\|white` | mean `is\|\|is not\|white`, sum unchanged |

Seed 223 broke 3 and gained 0. Each mean lost the place. The sum held. `not` was not dropped.

| Sentence | Before | After |
|---|---|---|
| `cuscus is not green at kame` | `cuscus\|kame\|is not\|green` | mean `cuscus\|\|is not\|green`, sum unchanged |
| `tahr is gray at cay` | `tahr\|cay\|is\|gray` | mean `tahr\|\|is\|gray`, sum unchanged |
| `during clee the opal is gray` | `opal\|clee\|is\|gray` | mean `opal\|\|is\|gray`, sum unchanged |

Shared gained 0.

The untrained copy is `untrained_span_none(701)`. Every row was left out. `bintur is dark at fjeld` already read `at|||fjeld` on the mean and `bintur|bintur||bintur` on the sum, so the carried check failed before a row could be kept. Combined applied false. There was no shared gain to compare.

Written false. `maslow_v01247_unseated` was not created. The copy is not installed.
