# Maslow v0.10.173 — Broad

**Status:** ran on the published weights, then on the training machine. The two logs match. Two copies were trained. The seated file was not installed over. The locked checkpoint was not overwritten. The window stayed 32 bytes. The second area was not opened. No decoder correction was applied. Scale was not run. This is not a 99.4% result. This is not autonomous learning.

Both lessons are the ordinary SPREAD rows rewritten as `during <place> the <entity> is [not] <color>` when that sentence fits in 32 bytes. The rest were dropped. The original eight were not lesson rows. Six reserved fronted sentences were not lesson rows. `during daylight the sky is blue` was not a lesson row. Its span gold is `sky|daylight|is|blue`. Its canonical gold is `sky|day|is|blue`. Those two are not the same string. On the reserved six, the canonical gold is the span gold.

| Arm | Lexicon | Rows kept of 1,344 | Exposures | Eight | Reserved span | Withheld |
|---|---|---|---|---|---|---|
| A | 14 entities, 6 contexts | 1,199 | 898 affirmative, 702 negative | Sum 2 of 8. Mean 2 of 8. | 6 of 6 and 6 of 6 | `the\|daylight\|is\|blue` on both poolings |
| B | 84 entities, 42 contexts | 942 | 1,143 affirmative, 457 negative | Sum 3 of 8. Mean 3 of 8. | 6 of 6 and 6 of 6 | `the\|daylight\|is\|blue` on both poolings |

The seated file was 8 of 8 and 8 of 8 before either copy. Arm A kept `mica is pale` and `silt is not white`. Arm B kept those two and `lichen is not yellow`. The other eight rows missed. The exposures are not the matched 800 and 800 from `spread`, because the longer rows did not fit the window. Diversity did not lift the withheld sentence and did not keep the eight. The reserved six were already exact on the narrow lexicon. Nothing was installed.

```text
maslow.exe broad
```
