# Maslow v0.10.147 — Absent context

**Status:** ran on the training machine. The protocol held, including reload. The installed file was not trained. The copy was not installed. Mean full 4 of 8. Sum full 3 of 8. Phase 1 is not this file. The seated `eight` score stays 3 of 8 and 3 of 8. Step 4 stays open. This is not a 99.4% result. This is not autonomous learning.

The context pointer now has one extra class. Its logit is fixed at 0. No parameter is added. The count stays 70,235. A word is kept only when its score is strictly greater. The class does not look for `at`. An empty field is empty. It is not a parser blank.

The slot loss no longer drops a missing place. That row trains the absent class. A place that is written still trains the word span.

`place` trains a copy for 200 steps on four pairs that are not the bare eight. Each pair is the same words with and without a place. The copy is scored on the bare eight and is not seated. Phase 1 still belongs to `eight` on the installed file.

## What the training machine printed

The copy stayed 70,235 parameters. The installed file was unchanged. Both poolings agreed except on `lichen`.

| Sentence | Sum | Mean | Sum exact | Mean exact |
|---|---|---|---|---|
| `chert is gray` | `chert\| \|is\|gray` | same | true | true |
| `fern is green at noon` | `fern\|noon\| \|green` | `fern\| \| \|green` | false | false |
| `mica is pale` | `mica\| \| \|pale` | same | false | false |
| `yew is dark at dusk` | `yew\| \|is\|dark` | same | false | false |
| `silt is not white` | `silt\| \|is not\|white` | same | true | true |
| `thorn is not blue at noon` | `thorn\|noon\|is not\|blue` | same | true | true |
| `basalt is not black` | `basalt\|black\|is not\|black` | same | false | false |
| `lichen is not yellow` | `lichen\|yellow\|is not\|yellow` | `lichen\| \|is not\|yellow` | false | true |

Mean full 4 of 8: `chert`, `silt`, `thorn`, `lichen`. Sum full 3 of 8: `chert`, `silt`, `thorn`. `fern` and `mica` have an empty relation. `yew` and the mean of `fern` have an empty place. `basalt` still puts `black` in the context slot. This is the copy. It is not the seated score. Phase 1 was not closed.

```text
maslow.exe place
```
