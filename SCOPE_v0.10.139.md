# Maslow v0.10.139 — Role rows

**Status:** ran on the training machine. The protocol held, including reload. The installed reader was not trained. The v0.10.138 mass log was not rewritten. No sentence was selected. Phase 1 stays open. Phases 2 and 3 were not run. Step 4 stays open. The original twenty were not scored. This is not a 99.4% result. This is not autonomous learning.

`rows` reads the frozen 70,235-parameter file. One block. Window 32. It does not train. It does not admit. It does not apply a color clash. It does not call `serve`. It does not call `route`. No frame answers a sentence. No rule is added for `is`, `at`, a color, or a name.

The mass suite is a regression check, not a generalization holdout. Eleven recorded sentences must still produce the recorded operation winners and the recorded fields. That includes the color wins (`addax` white, `bongo` green, `duiker` orange), the entity win (`nilgai`), the lost negations (`dibatag` stays on `is`, `blesbok` and `gemsbok` move to `is` on the mean), and the four operation hits whose other fields were wrong (`nilgai`, `duiker`, `lechwe`, `hirola` negatives). If any of those move, the read stops. The new sentences are not scored.

The holdout is 24 new sentences. The names are not in the mass suite. The parser admits none. Three cells are printed. They are not a cause.

- Position, color fixed as `gray`. Four sentences put a 4-byte name first, so `gray` starts at byte 8 and the place is 8 bytes. Four put an 8-byte name first, so `gray` starts at byte 12 and the place is 4 bytes. Name length and color position move together. They are not separated.
- Color length, name and place fixed at 5 bytes, so the color starts at byte 9. Length 4 is `blue` and `dark`. Length 6 is `orange` and `yellow`. A difference is those words, not length alone.
- Polarity, four pairs, color `black`, name and place 5 bytes. The affirmative color starts at byte 9. The negative color starts at byte 13, because `not` is in the sentence. Polarity and position move together. They are not separated. A mean winner of `is` on a negative is counted on its own. That is the lost-negation count. An empty relation is counted separately.

Every role row is printed, sum and mean, for every word. `point_split` decodes operation, entity, context, and outcome. Row 2 is printed and is not a decoded field. The relation string still comes from the operation winner. A tie keeps the earlier word.

The winner class is `new`, `color`, `copula`, or `preposition`. That is the vocabulary tag. A frozen file does not change when a word is repeated across sentences, so repetition is not a diversity treatment. The command does not assign a cause to length, position, polarity, or vocabulary. The counts are the measurement.

Nothing is admitted. No sentence is a phase 1 sentence. The agreeing file is not sent.

## What the training machine printed

Eleven regression sentences matched the recorded operation winners and the recorded fields. The read then scored the 24 new sentences. Each reading printed forwards 2. Admitted 0. Clash not applied. `serve` was not called. Reload loaded no checkpoint, took 0 forwards, and did not open the reader. The file was not rewritten. Parameters stayed 70,235.

The cell counts are hits on the intended word. They are not a cause.

| Cell | Sentences | Operation sum | Operation mean | Entity | Context sum | Context mean | Outcome |
|---|---:|---:|---:|---:|---:|---:|---:|
| position-early | 4 | 4 | 4 | 4 | 4 | 4 | 4 |
| position-late | 4 | 4 | 4 | 4 | 4 | 4 | 3 |
| length-4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 |
| length-6 | 4 | 2 | 3 | 4 | 4 | 4 | 4 |
| polarity-is | 4 | 4 | 4 | 4 | 4 | 4 | 4 |
| polarity-not | 4 | 4 | 4 | 4 | 4 | 3 | 4 |

Moving `gray` from byte 8 to byte 12 did not take the operation word off `is`. All 8 of those sentences hit `is` on both poolings. The late miss is the outcome, not the operation. `chipmunk is gray at coom` kept operation `is` and put the outcome on the word `is` (0.8523 sum over gray 0.1361, 0.4262 mean over gray 0.0340). Fields `chipmunk|coom|is|is` on both.

The only operation misses were length-6 words, and length 6 was not sufficient. `indri is orange at mbuga` put the operation on `orange` on both (0.5560 sum over is 0.0177, 0.0927 mean over is 0.0089). Fields `indri|mbuga||orange`. The relation was empty. The outcome row was still `orange`. `loris is yellow at pahoe` put the sum on `yellow` (0.6750 over is 0.3198) and the mean put `is` back (0.1599 over yellow 0.1125). `kiang is orange at dasht` kept `is` (0.6507 over orange 0.3403). `potto is yellow at dambo` kept `is`. A long color word is not the rule.

The four new negatives all kept operation `not` on both poolings. Mean relation `is` on a negative was 0 of 4. That does not clear the regression. `dibatag` still stayed on `is`. `blesbok` and `gemsbok` still moved to `is` on the mean. Lost negation is still in the recorded sentences.

Winner class on the 24, sum then mean. Operation: color 2 then 1, copula 22 then 23, new 0, preposition 0. Entity: new 24 then 24. Context: new 24 then 23, preposition 0 then 1. Outcome: color 23 then 23, copula 1 then 1. The context preposition is `coypu is not black at aqaba`: the mean context is `at` (0.1290) over `aqaba` (0.1217). The sum context stayed `aqaba`. Fields mean `coypu|at|is not|black`. The operation was `not`.

The entity row was the name on every holdout sentence. That is not the operation row. On the regression, `nilgai` still wins the operation row while the entity row is also `nilgai`. `duiker is not orange at sabkha` still puts `duiker` on the outcome row (0.7548 over orange 0.1762). `lechwe` still puts `lechwe` on the outcome row (0.5488 over green 0.4431). The other rows are what take the name, the color, `is`, or `at`.

Row 2 is not a decoded field. On these 24 its winner was the place. That is not a role assignment.

No holdout sentence was selected. A full mean is not the phase 1 close. Phase 1 still requires that decoded mean to be admitted and a different closed color to leave it `contradicted`. That was not run. `addax` still has no full relation.

```text
maslow.exe rows
```
