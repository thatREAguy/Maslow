# Maslow v0.10.31 — Candidate suites

**Status:** scored, not promoted. The v0.10.30 field score remains the control. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. No candidate is promoted. This is not a 99.4% result.

The control command is still `maslow.exe fieldscore`. These commands wrote side files and did not replace that control.

| Command | Variable | Held fixed |
|---|---|---|
| `exposure` | 15 added sentences, mixed with the original 36, for 20 steps | 70,235 parameters, 32-byte window, structural system |
| `window` | The same sentences and the same 20 steps, with a 64-byte window | 70,235 parameters, structural system. Positions past 32 reuse the last position. No new weights. |
| `capacity` | Nothing is trained | Opens only as a report. A larger model is not constructed. |

The added sentences are not the 20 scored paraphrases. They are new strings in the same pattern family. Two of them are longer than 32 bytes. Admission stays at 0.90 and still does not see the answer. A higher count is not a promotion.

## Measured on the training machine

Both candidates started from the locked checkpoint and ran 20 steps. The source file was unchanged. `capacity` stayed closed.

| Check | Control | Exposure, window 32 | Window, 64 bytes |
|---|---|---|---|
| Entity | 19/20 | 19/20 | 19/20 |
| Context | 9/20 | 20/20 | 20/20 |
| Relation | 6/20 | 8/20 | 8/20 |
| Outcome | 10/20 | 11/20 | 11/20 |
| Exact | 1/20 | 3/20 | 3/20 |
| Admitted | 3 | 0 | 0 |
| False admissions | 3 | 0 | 0 |
| Parameters | 70235 | 70235 | 70235 |

The totals for the 64-byte window match the 32-byte exposure run. A few individual predictions differ. The extra bytes did not raise a field total. Context is the field that moved. Relation and outcome did not. The three exact readings were withheld because none reached 0.90. The control's one exact reading was not one of those three. Zero false admissions is the threshold withholding every reading, not a proof that the confident readings are the correct ones.

Twenty steps is a probe. It is not a new reader, and it is not a reason to add parameters. The 24 missing questions were not part of this run.

The next live command is `polarity`. It continues from `maslow_v1030b_exposure.safetensors` for 20 steps on 12 assertion and negation pairs. The window stays 32. The parameter count stays 70,235. It does not open the leading checkpoint.

## Polarity, measured

The exposure file was unchanged. The leading checkpoint was not opened.

| Check | Exposure | Polarity |
|---|---|---|
| Entity | 19/20 | 17/20 |
| Context | 20/20 | 19/20 |
| Relation | 8/20 | 7/20 |
| Outcome | 11/20 | 11/20 |
| Exact | 3/20 | 4/20 |
| Admitted | 0 | 0 |
| False admissions | 0 | 0 |
| Parameters | 70235 | 70235 |

The extra exact reading is a negation. The assertion that had been exact, `grass looks green during the day`, became `is not`. Relation went down. Context and entity each lost a point. One wrong reading reached 0.935 and was still withheld, because its outcome was `none` and an empty outcome is not a mapped fact. The pairs taught negation strongly enough to damage the exposure result. This is not a promotion.

## Replay and cue, measured

Both started from the exposure file. Neither opened the leading checkpoint. The exposure file was unchanged. 70,235 parameters. Window 32. 20 steps.

| Check | Exposure | Polarity | Replay | Cue |
|---|---|---|---|---|
| Entity | 19/20 | 17/20 | 17/20 | 18/20 |
| Context | 20/20 | 19/20 | 18/20 | 19/20 |
| Relation | 8/20 | 7/20 | 13/20 | 7/20 |
| Outcome | 11/20 | 11/20 | 13/20 | 11/20 |
| Exact | 3/20 | 4/20 | 7/20 | 4/20 |
| Admitted | 0 | 0 | 3 | 0 |
| False admissions | 0 | 0 | 1 | 0 |

Replay is the change that moved relation and outcome. It trained the 15 exposure sentences again with the 12 polarity sentences and did not add the operation pointer. Six of the seven exact readings are assertions. One negation was exact. Context fell from 20/20 to 18/20.

The false admission is `the sky looks blue while the day lasts`, predicted `[sky|day|is|white]` at 0.918. Entity, context, and relation were right. The color was wrong, and the 0.90 rule stored it. Two other admissions were exact. A higher relation count with one false admission is not a promotion.

Cue used the same 12 polarity sentences as the polarity run and pointed role 0 at `not`, or at `is` when `not` is absent. Relation stayed at 7/20. Exact stayed at 4/20. Assertions were still read as `is not`. Pointing at the operation word, without replaying the exposure sentences, did not correct the negation bias. A wrong reading at 0.970 was withheld because its outcome was `none`.

Replay is the strongest side file so far. It is not the leading reader.

## Cumulative and fresh wording, measured

`cumulative` started from the exposure file, used the same 15 exposure sentences and 12 polarity sentences as replay, and added the operation cue. 20 steps. Window 32. 70,235 parameters. The exposure file was unchanged. The leading checkpoint was not opened. `heldout` did not train.

| Check | Replay, familiar 20 | Cumulative, familiar 20 | Replay, fresh 15 | Cumulative, fresh 15 |
|---|---|---|---|---|
| Entity | 17/20 | 19/20 | 11/15 | 11/15 |
| Context | 18/20 | 18/20 | 15/15 | 15/15 |
| Relation | 13/20 | 13/20 | 12/15 | 12/15 |
| Outcome | 13/20 | 13/20 | 14/15 | 13/15 |
| Exact | 7/20 | 6/20 | 7/15 | 7/15 |
| False admissions | 1 | 1 | 2 | 2 |

The cue did not raise exact accuracy. On the familiar 20 it dropped exact from 7 to 6 and raised entity from 17 to 19. Relation stayed at 13. Both files admitted `the sky looks blue while the day lasts` as white. Replay did that at 0.918. Cumulative did it at 0.946.

On fresh wording, context was 15/15 for both. The seven exact readings are assertions. None of the three fresh negations was exact. Both files made the same two false admissions: `blue stays on the day sky` was read as sun at 0.989, and `green stays on day grass` was read as sun at 0.934. When the color word comes first, the entity head says sun.

Coal and sunset were 0/4 for both. Coal was read as grass or sky. Sunset was read as night. One coal reading reached 0.935 and was withheld because the relation was `query`, which is not a mapped fact.

The fresh 7/15 shows that the earlier 7/20 was not limited to those twenty strings. It does not clear the false admissions. Replay remains the reference side file because the cue did not improve it. Neither file replaces the leading reader.

## Control, attention, and position, measured

The locked reader was scored and not trained. Attention was read and not trained. `positions` continued from the replay file for 20 steps and did not replace that file. 70,235 parameters. Window 32.

| Check | Leading, fresh 15 | Replay, fresh 15 | Positions, fresh 15 | Positions, familiar 20 |
|---|---|---|---|---|
| Entity | 14/15 | 11/15 | 12/15 | 19/20 |
| Context | 14/15 | 15/15 | 15/15 | 20/20 |
| Relation | 3/15 | 12/15 | 12/15 | 12/20 |
| Outcome | 10/15 | 14/15 | 13/15 | 15/20 |
| Exact | 3/15 | 7/15 | 8/15 | 7/20 |
| False admissions | 4 | 2 | 1 | 1 |

The locked reader's three exact readings are the three negations. On the assertions it predicted `is not`, and four of those crossed 0.90. Coal and sunset stayed 0/4. Sunset was read as night.

Role 1 does not explain the sun label by looking at a sun word. On `blue stays on the day sky` the replay entity role put 0.813 on `stays`. The leading entity role put 0.453 on `stays`. Neither selected `sky`. On `blue by day is the sky`, both selected `sky`. On `day snow keeps not green`, the operation role selected `green`, not `not`. The replay entity role did select `snow` on that sentence. The sun prediction is a label from a pointer that missed the subject, not attention to the word sun.

The position sentences raised fresh exact from 7/15 to 8/15 and familiar entity from 17/20 to 19/20. Context on the familiar 20 reached 20/20. They also stored two wrong facts. `during daylight the sky is blue` was admitted as gray at 0.915. `day grass keeps not blue` was admitted as `is` at 0.947. The color-first sun error remained below 0.90. This is not a promotion. Replay remains the reference side file. The fresh sentences are still irregular order, so the 8/15 is not a natural-language result.

The position file was read after training. It did not move role 1 onto the subject. On `blue stays on the day sky` the entity mass rose from 0.813 on `stays` to 0.849 on `stays`. On `grass keeps green by day` it rose from 0.606 on `keeps` to 0.680 on `keeps`. On `blue by day is the sky`, replay had selected `sky` at 0.443. The position file selected `is` at 0.431. On `day snow keeps not green`, the entity role stayed on `snow`, and the operation role moved from `green` to `keeps`. It still did not select `not`. Inverted order trained the pointer further onto the verb.

## Ordinary sentences, measured

`ordinary` continued from the replay file for 20 steps. Window 32. 70,235 parameters. The operation cue stayed off. The position file was not the source. The replay file was unchanged.

| Check | Replay, familiar 20 | Ordinary, familiar 20 | Ordinary, natural 12 | Ordinary, irregular 15 |
|---|---|---|---|---|
| Entity | 17/20 | 20/20 | 11/12 | not the language score |
| Context | 18/20 | 19/20 | 12/12 | |
| Relation | 13/20 | 13/20 | 6/12 | |
| Outcome | 13/20 | 15/20 | 10/12 | |
| Exact | 7/20 | 9/20 | 5/12 | 9/15 |
| False admissions | 1 | 0 | 0 | 1 |

The three familiar admissions were exact: green grass twice, and white snow. The earlier white-for-blue admission stayed under 0.90. On the natural sentences, `the sky during the day is blue` was admitted at 0.931 and was exact. Nothing else on that set was admitted.

The entity role selected `sky` at 0.843 on `the sky is blue`, at 0.619 on `in the day the sky is blue`, and at 0.599 on `the sky is not blue at night`. The second of those was not a training sentence. The operation role selected `blue` and `night`, not `is` and not `not`. Relation on the natural set stayed at 6/12. Several assertions were read as `is not`, and several negations were read as `is`.

On the irregular probe, `blue stays on the day sky` was read as sky rather than sun, at 0.625. `grass keeps green by day` was admitted as blue at 0.964. That one false admission keeps this file from replacing the replay file as a clean candidate. It is the best familiar score so far. It is not the leading reader.

## Operation register, measured

`opread` continued from the ordinary file for 20 steps. The operation head read the lexical word under its pointer. The cue marked `not` when it was present and `is` otherwise. The parameter count stayed 70,235. The ordinary file was unchanged.

| Check | Ordinary, familiar 20 | Opread, familiar 20 | Ordinary, natural 12 | Opread, natural 12 |
|---|---|---|---|---|
| Entity | 20/20 | 18/20 | 11/12 | 11/12 |
| Context | 19/20 | 20/20 | 12/12 | 11/12 |
| Relation | 13/20 | 15/20 | 6/12 | 9/12 |
| Outcome | 15/20 | 15/20 | 10/12 | 9/12 |
| Exact | 9/20 | 10/20 | 5/12 | 4/12 |
| False admissions | 0 | 3 | 0 | 0 |

The three false admissions are dropped negations at high confidence. `snow is not green during daylight` was admitted as `is` at 0.993. `grass is not blue during the day` was admitted as `is` at 0.967. `daylight grass is not blue` was admitted as `is` at 0.965. The natural set admitted three exact assertions and no false fact. The irregular probe fell from 9/15 to 7/15 and admitted `green stays on day grass` as sky at 0.960.

The pointer did not move. After training, role 0 still peaked on `blue` at 0.297, on `blue` at 0.185, and on `night` at 0.188. It did not peak on `is` or `not`. The head was therefore classifying the color word, or the time word, as the operation. That is why a dropped negation became more confident rather than less. Relation rose, and the false admissions rose with it. This file does not replace the ordinary file. Extra parameters are not justified by a pointer that never reached the function word.

## Isolation, measured

`isolate` trained four cells from the ordinary file for 20 steps. The sentences and their order matched. No parameters were added. The ordinary file was unchanged. The earlier operation file was not reused.

The forced read ran first, with no training. On the ordinary file the operation register stayed contextual. Placing role 0 on `not` predicted `query` at 0.998, not `is not`. Placing it on `is not` did the same. The free reading of `grass is not blue during the day` was already `is not` at 0.695, so forcing the pointer onto the function words removed a negation the mixture had been carrying.

On the earlier lexical file, the free reading of that sentence was `is` at 0.974. Placing role 0 on `not` predicted `is not` at 1.000. Placing it on `is not` predicted `is not` at 0.969. Placing it on `is` predicted `query` at 0.813. The lexical head can read the word `not`. It does not see that word unless the pointer is moved there by hand.

| Cell | Lexical | Cue | Familiar exact | Familiar relation | Familiar false | Natural exact | Natural relation | Natural false |
|---|---|---|---|---|---|---|---|---|
| Ordinary, no extra steps | No | No | 9/20 | 13/20 | 0 | 5/12 | 6/12 | 0 |
| Continue | No | No | 11/20 | 14/20 | 0 | 4/12 | 6/12 | 0 |
| Cue only | No | Yes | 12/20 | 14/20 | 0 | 4/12 | 6/12 | 1 |
| Lexical only | Yes | No | 10/20 | 15/20 | 3 | 3/12 | 7/12 | 0 |
| Both | Yes | Yes | 10/20 | 15/20 | 3 | 4/12 | 9/12 | 0 |

The familiar exact gain to 11/20 is the extra 20 steps. The cue does not move relation. It adds one natural false admission: `by day the grass is not blue` stored as sun at 0.921. The lexical register is what raises relation, and it is also what stores the three dropped negations, at 0.996, 0.972, and 0.973. Adding the cue on top of that register raises natural relation from 7/12 to 9/12 and leaves those three false admissions in place. Every cell still peaks on `blue` or `night`, not on `is` or `not`.

`both` repeats the earlier operation-file scores. Nothing here replaces the ordinary file. The contextual head does not know `not` when it is shown the word. The lexical head does, and its pointer does not go there.

## Temporal trace, measured

`temporal` did not train. It read the ordinary file only. The isolation files stayed closed. Pooled is the role average. Frontier is the same five heads on the hidden state at the last byte of the newest word. Only the completed sentence was scored, and only its operation. A prefix was not a failure.

| Sentence | Expected | Pooled final | Frontier final | Pooled fields | Frontier fields |
|---|---|---|---|---|---|
| the sky is blue | is | is | is | assert sky is day blue | assert snow is night yellow |
| the sky is not blue | is not | is | is | assert sky is day blue | assert grass is day blue |
| the grass is green | is | query | is not | query grass is day green | negate sun is day gray |
| the grass is not green | is not | query | is not | query grass is day green | negate sun is day green |
| the night sky is dark | is | is | is not | assert sky is night dark | negate sun is day green |
| is the night sky dark | query | query | is not | query sky is night none | negate sun is day green |

Six sentences. Pooled operations matched 3. Frontier operations matched 2. The two readouts agreed on 2. The frontier match is the operation only. Its other fields were wrong on every sentence, including the two it matched.

The intermediate step is the result. On both negation sentences, the frontier said `is not` at the completed word `not`, at 1.000 for sky and 0.993 for grass, with the entity still sky or grass. The pooled reading at that same word said `query`. After `blue`, the frontier returned to `is` and the entity became grass. After `green`, the frontier kept `is not` and the entity became sun. The negation was visible for one word and was not retained. Pooled never said `is not` on these six sentences.

Pooled did separate mode. `the night sky is dark` finished as `is`. `is the night sky dark` finished as `query`. The frontier finished the question as `is not`. Nothing is promoted. The ordinary file stays the reference.

## Next, not scored

The selective comparison has been scored below.

## Selective update, measured

The ordinary file was not changed. Each operation readout has 8,774 parameters. Training used 1,540 backbone passes. The entity stayed in the frozen pool and was correct on 7 of 12 sentences. Coal was read as sky. Both dusk sentences were read as sun. Evaluation used 24 passes.

| Sentence | Expected | Pooled | Shared final | Shared step | Select final | Select step |
|---|---|---|---|---|---|---|
| the sun is yellow by night | is | is | is | is | is | is |
| the grass is green at dusk | is | is | is not | is | is | is |
| the snow is white at night | is | is not | is not | is not | is not | is |
| the coal is black | is | query | is | is | is | is |
| the sun is not yellow by night | is not | is not | is not | is not | is not | is not |
| the grass is not green at dusk | is not | is not | query | is not | is not | is not |
| the snow is not white at night | is not | is not | is not | is not | is not | is not |
| the coal is not black | is not | query | is | is not | is | is not |
| is the sun yellow | query | query | query | uncertain | is | uncertain |
| is the grass green | query | query | query | uncertain | query | uncertain |
| is the snow white | query | query | is | uncertain | is | query |
| is the coal black | query | query | query | uncertain | query | query |

Final operations: pooled 9/12, shared final 6/12, shared step 7/12, select final 8/12, select step 10/12. Polarity at the word `not` and at the end: pooled 0/4, shared final 0/4, shared step 4/4, select final 0/4, select step 4/4. Questions: pooled 4/4, shared final 2/4, shared step 0/4, select final 2/4, select step 2/4. Uncertain before the cue: shared step 17/20, select step 16/20, and 0/20 for the three readouts that were not trained to say it.

The 4/4 polarity counts are the step label. Those two readouts were told the sentence's operation at every word from `not` onward. The final-only readouts were not, and none of them said `is not` at that word. Several said it on the next word and then kept it. They never did so for coal. Step supervision also left completed questions uncertain: all four for the shared state, and two for the selective state.

The selective gate did one thing the others did not. On `the snow is white at night` it stayed `is` while the pool and the other three readouts changed to `is not`. It did not earn a promotion. The pool remains the one that finishes every question as a question.


## Retention, measured

The ordinary file was not changed. Training used 1,540 backbone passes. Each readout has 8,970 parameters. Evaluation used 12 passes: one sentence pass and one word-table pass, with no prefix reprocessing.

| Sentence | Expected | Pooled final | Frontier final | Temporal final |
|---|---|---|---|---|
| the sun is yellow by night | is | is, sun | is, sky | is not, sky |
| the sun is not yellow by night | is not | is not, sun | is, sky | is not, sky |
| the coal is black | is | query, sky | is, sky | is, sky |
| the coal is not black | is not | query, sky | is, sky | is not, sky |
| is the coal black | query | query, sky | is, sky | query, snow |
| is the sun yellow | query | query, sun | is, snow | is, sun |

Final operations: pooled 4/6, frontier 2/6, temporal 4/6. Polarity counted as survived only when `is not` was present at the word `not` and still present at the end: pooled 0/2, frontier 0/2, temporal 0/2. Revised and kept: 0/2 and 0/2. Mode survived: pooled 2/2, frontier 0/2, temporal 1/2. Entity stayed means the entity at the subject word matched the entity at the end, not that it was the right entity: pooled 6/6, frontier 4/6, temporal 0/6. No condition said `coal`.

The strict polarity count hides the trace. On `the sun is not yellow by night`, the frontier said `is not` at `not` and said `is` at `yellow`. The pool said `query` at `not`, then `is not` from `yellow` through `night`, with the entity still sun. The temporal state said `is` at `not`, then `is not` from `yellow` through `night`, with the entity sky. On `the sun is yellow by night`, which has no `not`, the temporal state finished `is not`. The carried state did not keep polarity better than the pool, and it did not keep the entity at all. Nothing is promoted.

## Split mode and polarity, measured

Selective-step was not trained again and its file did not change. The ordinary file did not change. Each seed has 17,288 parameters. Training used 1,540 shared backbone passes in 9.53 seconds. Evaluation used 144 passes in 0.279 seconds. Process peak RSS was 9,949,184 bytes. That figure is the process high-water mark, not the readout. Four seeds were scored. None is promoted.

| Seed | Mode | Polarity | Both | Negative questions | In-vocabulary reconstruction | Grammar admitted correct | Grammar admitted false |
|---|---|---|---|---|---|---|---|
| 9101 | 16/16 | 12/16 | 12/16 | 0/4 | 5/14 | 11 | 4 |
| 9102 | 16/16 | 12/16 | 12/16 | 0/4 | 5/14 | 11 | 4 |
| 9103 | 16/16 | 12/16 | 12/16 | 1/4 | 5/14 | 10 | 3 |
| 9104 | 16/16 | 11/16 | 11/16 | 0/4 | 5/14 | 11 | 3 |

Mode was assertion or question on every sentence, including the four negative questions. The selective-step reference has no class for a negative question. On the positive questions it finished `uncertain`, `uncertain`, `query`, `query`.

The polarity misses are the untrained combination, with two exceptions. Seed 9104 left `the sun is not yellow by night` positive at 0.885, under the admission line. Seed 9103 called `the snow is white at night` negative at 0.929 and would have admitted it. The same seed was the only one to finish `is the sun not yellow` as question plus negative, at 0.765, so it was not admitted. The other three negative questions stayed positive at 0.96 or above and were admitted. Those are false grammar admissions.

The 5/14 reconstruction count is not five complete facts. Two are the snow sentences, where entity, context, and outcome agreed. Three are positive questions with no stated context, so an invented context was not penalized. `is the sun yellow` still said clouds. Both dusk sentences are outside the frozen context list. At `dusk` the entity changed from grass to sun. Coal remained sky, and black remained green. Those misses belong to the frozen pool.

The polarity gate explains the weak sun negation. At `sun` the state was already positive. At `is` its gate was about 0.04, so it kept that early decision. At `not`, seeds 9101 and 9102 opened the gate only to about 0.60 and finished near 0.55. Seed 9104 opened it to 0.429 and never revised. Seed 9103 opened it to 0.971 and revised at 0.926. The average polarity gate at `not` was 0.611 to 0.986. The mode gate at `not` was lower, 0.454 to 0.782, and mode stayed assertion. Nothing is promoted.

## Transfer, measured

The readout stayed at 17,288 parameters. The backbone stayed frozen. Ordinary and the selective-step file were unchanged. Four seeds. 79 rows and 20 steps in every condition. Control and minimal ran 1,540 forwards because sentences longer than the window were skipped. Balanced and hierarchical ran 1,580 because the repeated short questions fit. Train time was 9.46 to 9.90 seconds. Eval was 80 forwards and 136 to 154 milliseconds. Peak RSS was 10,326,016 bytes, then 10,682,368. That is the process high-water mark.

| Seed | Control | Minimal | Balanced | Hierarchical |
|---|---|---|---|---|
| 9101 | familiar 2/3, transfer 2/3, held 2/2, unfamiliar 1/2, strict 1/8 | 2/3, 2/3, 2/2, 1/2, 1/8 | 1/3, 3/3, 2/2, 1/2, 0/8 | 3/3, 3/3, 2/2, 2/2, 1/8 |
| 9102 | 2/3, 3/3, 2/2, 1/2, 1/8 | 2/3, 2/3, 2/2, 0/2, 1/8 | 2/3, 3/3, 2/2, 2/2, 1/8 | 2/3, 3/3, 2/2, 1/2, 0/8 |
| 9103 | 1/3, 3/3, 2/2, 0/2, 0/8 | 2/3, 3/3, 2/2, 1/2, 1/8 | 3/3, 3/3, 2/2, 1/2, 1/8 | 2/3, 3/3, 2/2, 1/2, 0/8 |
| 9104 | 2/3, 3/3, 2/2, 1/2, 1/8 | 2/3, 3/3, 2/2, 1/2, 1/8 | 3/3, 3/3, 2/2, 1/2, 1/8 | 3/3, 2/3, 2/2, 2/2, 1/8 |
| Confidence-only false | 4, 4, 5, 3 | 5, 5, 5, 5 | 7, 7, 7, 7 | 8, 8, 7, 6 |
| Evidence admitted | 1, 1, 0, 1 | 1, 1, 1, 1 | 0, 1, 1, 1 | 1, 0, 0, 1 |

Evidence false admissions were 0 in every seed. The only admitted fact was snow, night, white, positive, and only when that whole reading was right. The sun witness never matched because `the sun is not yellow by night` was read as day, not night.

The control never saw a negative question. It still scored 2/2 on `is the sky not gray` and `is the grass not blue`, and 2/3 or 3/3 on sun, snow, and coal questions. Those grammar hits are mode plus polarity. They are not evidence that the four sky and grass lessons transferred. Minimal did not raise the transfer count. Coal stayed sky, and black stayed green, in every condition. Ember stayed sun, and red stayed white. Dusk grass stayed sun, and its polarity stayed unresolved except when hierarchical called it positive or negative. The unfamiliar counts are grammar matches on the wrong words.

Strict reconstruction was 0/8 or 1/8. The one hit was the snow sentence. Questions with no stated context invented day or clouds, so they were not complete facts. Positive questions stayed unresolved in the control and the minimal run. Hierarchical finished `is the sun yellow` as positive on all four seeds, and on two seeds it also called the white snow sentence negative. Equal exposure made the wrong content more confident. The balanced and hierarchical files stay. Nothing is promoted.

## Ground, measured

`ground` did not train and did not open the reader. Neural parameters added: 0. The balanced and hierarchical files were unchanged.

| Check | Result |
|---|---|
| Named without a fact | true. Facts after naming: 0 |
| Entity held when `at dawn` arrived | true |
| Absent context is not dawn | true |
| Known context with no fact is missing, not an unknown word | true |
| Existing negation pattern on `pine` | true |
| Facts after two witnesses | 2 |

`pine is warm` was recognized and not stored. The entity stayed `pine` because the sentence still began with `pine`, not because a neural state survived. Nothing is promoted.

## Integrate, measured

`integrate` did not train and did not add neural parameters. The balanced and hierarchical files were unchanged. Neural facts stored: 0.

| Check | Result |
|---|---|
| Tight budget before any open | refused |
| Pine, one witness | unverified |
| Pine, same source again | same source |
| Pine, second witness | consistent. `pine is warm at dawn` |
| `the snow is white at night` | structural. The reader was not opened |
| A question | stayed neural |
| `the grass is green at dusk` | structural after `dusk` was named |
| Ember, from the name list | entity `ember`, outcome `red` |
| Names | 112. Reader parameters stayed 70,235 |
| Hot and cold at dawn | refused, both contradicted |
| Reload without the checkpoint | `pine is warm at dawn`. Ember was still a name |

The eight-sentence reconstruction used the names for entity, attribute, and context. The hierarchical readout was asked only for mode and polarity, and only when the construction was not already known. Three seeds scored 8/8. Seed 9104 scored 7/8 because `is the coal not black` stayed positive. The structural side of that sentence was still `coal`, absent, `black`.

`is the ember not red` was question and negative on every seed, and the entity stayed `ember`. That is the name joined to the grammar. It is not the closed neural entity head learning `ember`. The neural head was not used for the word.

The previous complete reconstruction, which required the neural heads to name every field, was 1/8. This hybrid count is higher. It does not replace that reader. Nothing is promoted.

The 31/32 figure is three seeds at 8/8 and one seed at 7/8. It is an integration result. It is not general grammatical understanding, and the names were registered by the harness.

## Vocab, measured

`vocab` did not open the reader. The harness registered the names. Maslow did not discover them. Neural parameters added: 0. Questions were not sent to the reader, so the zero neural count does not include questions.

| Entities | Grammar | Recalled | Unseen | Ambiguous | Neural opens | Ask | Median | p95 | Lexicon |
|---|---|---|---|---|---|---|---|---|---|
| 100 | 100/100 | 89/89 | 10/10 | 2/2 | 0 | 165 us | 1400 ns | 1400 ns | 5,951 bytes |
| 1,000 | 1,000/1,000 | 989/989 | 10/10 | 2/2 | 0 | 1,859 us | 1400 ns | 1700 ns | 61,301 bytes |
| 10,000 | 10,000/10,000 | 9,989/9,989 | 10/10 | 2/2 | 0 | 17,938 us | 1400 ns | 1800 ns | 614,801 bytes |

Peak RSS was 27,631,616 bytes. That is the process high-water mark. Reload without the checkpoint said `v00001 is open at dawn` and refused `v00000` as contradicted. The name count was 10,005, which is the original five entities plus the 10,000 registered names.

The recalled count is the admitted facts except the contradicted entity. Hot and open stayed compatible. Hot and cold at the same dawn were contradicted in this lexicon. The grammar score is the existing sentence pattern applied to new names. It is not a new grammar. The unseen set is ten sentences at every stage, and the ambiguous set is two sentences at every stage. Nothing is promoted.

## Mixed, measured

`mixed` did not add neural parameters and did not store a neural reading. The harness registered the names. Seed 9101 was the only readout opened. A tight budget refused before any open.

| Names | Consistent recall | Missing | Familiar stayed structural | Question routed to the reader | Unknown refused | Ambiguous refused | Neural grammar | Opens | Forwards | Facts stored |
|---|---|---|---|---|---|---|---|---|---|---|
| 100 | 88/88 | 10/10 | 88 | 2 | 2 | 1 | 2/2 | 2 | 4 | 0 |
| 1,000 | 988/988 | 10/10 | 988 | 2 | 2 | 1 | 2/2 | 2 | 4 | 0 |
| 10,000 | 9,988/9,988 | 10/10 | 9,988 | 2 | 2 | 1 | 2/2 | 2 | 4 | 0 |

One fact stayed unverified and was withheld. Hot and cold at the same dawn stayed contradicted. Reload without the checkpoint said `v00002 is hot at dawn`, refused `v00000`, and withheld `v00001`. The question was still routed to the reader after reload. The fact did not need it.

The two neural sentences were `is the v00002 hot` and `is the v00002 not hot`, repeated at every scale. Both were question/positive and question/negative. The words `v00002` and `hot` came from the name list, not from the neural entity head. Unknown, ambiguous, and familiar counts are those fixed probes. They did not grow with the lexicon. Neural opens stayed at 2 while the familiar set grew to 9,988. Nothing is promoted.

The pass did not require those predictions. In `mixed`, the command fails if the route opens the wrong path or stores a neural fact. `grammar.matched` is printed and is not compared with the number asked. Both predictions were correct on this run. That is not the acceptance rule.

Four limits remain. An unknown word is refused, so this route does not acquire vocabulary. The neural sample is the same two sentences at every scale. Each open builds a new gate with a fresh budget, so depletion across opens was not measured. `settle` reads one entity slot, then writes by scanning every fact. `settle_all` does that once per slot on reload.

## Adapt, measured

`adapt` did not add neural parameters and did not store a neural fact. Seed 9101 was the only readout. The harness supplied the names and confirmed every reading. It did not read the answer key.

| Check | Result |
|---|---|
| Indexed facts | 10,001, including one contradiction |
| Index time | 58,472 us, then a 1,500 ns median ask |
| Missing fact | Structural. The reader stayed closed |
| Ambiguous sentence | Refused |
| Unknown word `quark` | Clarified, then named `entity` by the harness |
| `quark is hot at dawn` | Reconstructed with no open |
| Held-out questions | 100, across 4 forms, each at most 32 bytes |
| First pass | 100 opens, 200 forwards, grammar 18/100 |
| Shared budget | 401,000 to 1,000. The next open was refused before load |
| Second pass | 100 replayed, 0 opens, retained grammar 18/100 |
| Unconfirmed | 20/20 still neural. One of them opened, 2 forwards |

Reload without the checkpoint said `quark is hot at dawn`, refused `v00000`, kept one confirmed question structural, and left an unconfirmed question neural.

The 18/100 score requires the readout's mode and polarity together with the registered words. Those words were looked up, not predicted. The pass did not require the score. The harness confirmed the 82 misses as well, so a wrong reading is now replayed without the reader. The cost drop is for those exact sentences. The 20 unconfirmed questions did not inherit it. Nothing is promoted.

## Revise, measured

`revise` did not add neural parameters and did not store a neural fact. Seed 9101 was the only readout. The harness supplied every correction. It did not discover one.

| Check | Result |
|---|---|
| Probes | 100. Question 50, assertion 50, positive 50, negative 50 |
| Structural regression | Recall held, contradiction held, a missing fact stayed missing |
| First pass | 100 opens, 200 forwards, grammar 45/100 |
| Shared budget | 401,000 to 1,000. The next open was refused before load |
| Uncorrected misses made consistent | 0 |
| Corrections supplied | 55. All 100 retained |
| Exact replay | 100, with 0 second opens |
| Equivalent sentences | 40/40 still neural. None were corrected |

Reload without the checkpoint replayed 100/100, kept the 55 revisions, refused the contradicted fact, and left an unseen equivalent sentence neural.

The 45/100 score is the readout's mode and polarity together with words that were looked up. The 55 misses were replaced by the probe label, not by another reading. Replay then says that label. It does not say that the reader changed its mind. The 40 equivalents did not inherit the correction, so the cost drop is for those exact sentences. Nothing is promoted.

## Consolidate, measured

`consolidate` did not open the reader, did not add a parameter, and did not write a parser rule. It loaded the 100 corrected exposures. A frame was kept only when the same alignment repeated at least three times and each open slot had at least two fillers.

| Check | Result |
|---|---|
| Exposures | 100. Patterns derived 8. Rules stored on disk 0. Lexicon 12,144 bytes |
| Unseen sentence | `is the lamp not red` → question, negative, lamp, red |
| Parser | That sentence still routes to the reader. The frame is not a parser arm |
| Equivalents | 40/40 structural. Wrong 0. Unbound 0. Ambiguous 0. No correction was supplied |
| Adversarial | Wrong 0. Eleven shifted or mistyped sentences stayed unbound. A positive question stayed positive |
| Ledger | Facts unchanged. The reconstructed assertion was not stored and stayed missing. `v00000` stayed contradicted |
| Neural opens | 0 |
| Reload | The same 8 frames were derived again. The lexicon still has no pattern line |

The 8 frames are the templates already present in the corrected set: question and assertion, with and without `not`, with and without context. Support ran from 9 to 16. New names filled those frames only when they were already registered as the right kind of word. The labels being reused were the corrected labels, including the 55 the harness supplied. This is not a new grammatical discovery, and it is not a promotion.

## Unify, measured

`choose()` stayed the parser gate. `unify` is the other path. It tries the parser, then a frame derived from the corrected exposures, and only then a neural route. A bound sentence is asked of the ledger. A missing fact stays missing. A contradicted fact is refused. A frame does not become a fact.

| Check | Result |
|---|---|
| Equivalents | 40/40 bound. Frame 40. Parser 0. Wrong 0. Ledger missing 40 |
| `is the lamp not red` | Frame: question, negative, lamp, red. Ledger missing |
| `choose()` | Still neural for that sentence |
| Known fact | `what is v00002 at dawn` and `is v00002 hot at dawn` both said `v00002 is hot at dawn` |
| Different attribute | `is v00002 cold at dawn` stayed missing |
| Contradiction | `what is v00000 at dawn` refused |
| Unknown order | `the lamp red is` stayed neural. The reader was not opened |
| Scale | 10,000 separate `open at dawn` facts recalled, one of them through a frame, and a frost query stayed missing |
| Revocation | A witness removed its own confirmation and the frame was not kept. A stranger could not |
| Dispute | Two frames for one sentence stored nothing |
| Reload | The same answers, with the checkpoint unloaded. Neural opens 0 |

The parser count is zero because those equivalents say `at frost the pine is hot`. The handwritten parser expects `at frost pine is hot` and misses the `the`. The derived frame kept it. The 40 are still the same arrangements with different registered words. Nothing is promoted.

## Pace, measured

`pace` keeps the derived frames in an index. An exposure updates its own signature. A query does not derive the frames again. The 70,235-parameter reader opens only after the gate allows it, and the reading is not stored.

| Exposures | Patterns | Index matched a full rebuild | Insert | Full rebuild | Queries | Median | p95 |
|---|---|---|---|---|---|---|---|
| 100 | 4 | yes | 1,084 µs | 585 µs | 320 | 2,600 ns | 3,000 ns |
| 1,000 | 4 | yes | 22,226 µs | 19,430 µs | 320 | 2,700 ns | 3,100 ns |
| 10,000 | 4 | yes | 2,502,861 µs | 2,060,502 µs | 320 | 2,800 ns | 3,100 ns |

The insert time is only the new exposures at that step: 100, then 900, then 9,000. Query time barely moved. Pattern count stayed at 4 because the 10,000 sentences use 4 templates. The full rebuild did not stay flat. At 10,000 exposures it took 2.1 seconds, and inserting those 9,000 exposures took 2.5 seconds. The query is cheap. Building the index is not.

| Check | Result |
|---|---|
| Affirmative | `v00002 is not hot at dawn` returned `v00002 is hot at dawn` |
| Negative | `lamp is shut at dawn` returned `lamp is not shut at dawn` |
| Missing | `what is v00002 at frost` stayed missing |
| Contradicted | `what is v00000 at dawn` was refused |
| Revocation | Dropping one witness dropped the frame |
| Neural | `the lamp hot is` opened 3 times, 6 forwards, and said assertion/negative. That reading was not scored and was not stored |
| Budget | The fourth open was refused before the checkpoint was loaded. Active parameters returned to 0 |
| Memory | Peak RSS 32,632,832 bytes. That is the process high-water mark, not the index |
| Reload | The same four answers. `is the p00000 not hot` was the retained reading and the fact was still missing. Neural opens 0 |

Nothing is promoted.

## Tally, measured

`pace` inserted each exposure by recounting every member of its pattern. That recount is the quadratic cost. `tally` keeps a count of distinct entities, attributes, and contexts on the pattern and updates the count when an exposure is added or removed.

The training-machine run used one question pattern. 128 tests passed. The reader was not opened.

| Exposures added | Ledger | Index | Per exposure | Ratio to previous band | Rows | Counters |
|---|---|---|---|---|---|---|
| 100 | 225 µs | 457,900 ns | 4,579 ns | 100 | matched | matched |
| 900 | 2,438 µs | 3,933,300 ns | 4,370 ns | 95 | matched | matched |
| 9,000 | 22,636 µs | 37,435,800 ns | 4,159 ns | 95 | matched | matched |

Ledger time is naming and the two confirmations. Index time is only `observe`. Ratio 100 would be the same index time per exposure as the previous band. The last band was slightly faster, not slower. A repeated entity stayed in the pattern until its last exposure was removed. One unseen sentence still filled the frame.

The row check compared the one signature and its support with a full rebuild. With one pattern, that is one row. It is not a check across many grammatical shapes.

`pace` at 10,000 exposures, on four patterns, spent 2.5 seconds inserting the last 9,000. That clock included the ledger and the member scan. This clock splits them, and it uses one pattern rather than four, so the two runs are not a paired benchmark. What changed is the shape: index time per exposure no longer rose with the pattern.

The reader stayed closed. `open_reader` is still outside this command. A flat time on one pattern is not evidence that many different patterns stay cheap. Nothing is promoted.

## Cycle, measured

129 tests passed. `cycle` is one turn. A known sentence stayed structural. A miss opened the existing reader only after the gate allowed it. The neural fields were not stored. The corrections were supplied, witnessed, and replayed without another open. Three supplied corrections of one shape filled a fourth sentence that was not corrected. The next miss was refused before the checkpoint was loaded. Reload used no reader.

| Check | Result |
|---|---|
| Known fact | `what is lamp at dawn` reconstructed. Opens 0 |
| Contradiction | `what is v00000 at dawn` refused. Opens 0 |
| Missing | `what is lamp at frost` stayed missing. Opens 0 |
| Three misses | `question/negative` on each. Stored before correction: false. Active after release: 0. Opens 3. Forwards 6 |
| Replay | Opens 0. The three sentences stayed readings, and the facts were still missing |
| Uncorrected equivalent | `is the coal not black` was a frame: question, negative, coal, black, missing |
| Budget | `the lamp hot is` refused before load. Model opened: false |
| Ledger | 750 bytes |
| Memory | Peak RSS 8,863,744 bytes. That is the process high-water mark, not the pattern list |
| Reload | Known, contradicted, 3/3 readings, and the frame. Checkpoint loaded: false. Neural opens 0 |
| Patterns | apply walked 1 pattern |

The printed neural line is mode and polarity only. It does not score entity, context, or outcome. All three lines said `question/negative`, which is the supplied grammar, and that match was not a pass condition. The frame exists because three supplied corrections shared a shape. The reader did not derive it.

That run walked 1 pattern. One pattern cannot show that many grammatical shapes stay cheap. Nothing is promoted.

## Shape, measured

130 tests passed. `shape` stored the reader's mode, polarity, entity, context, and outcome before any correction. Relation is not a field of that readout, so the correction supplies it. None of the three live proposals matched. All three were corrected. The injected polarity flip is not a neural result. A withheld proposal stayed unverified. One revoked witness dropped the frame. The next open was refused before the checkpoint loaded. Reload used no reader.

| Check | Result |
|---|---|
| Known, contradiction, missing | Structural |
| Injected | Proposed positive. Kept negative. Not a reader result |
| `is the lamp not hot` | Proposed question/negative, sky, day, none. Supplied lamp, hot. Corrected |
| `is the pine not warm` | Proposed question/negative, grass, night, white. Supplied pine, warm. Corrected |
| `is the ember not red` | Proposed question/negative, sun, day, white. Supplied ember, red. Corrected |
| Neural totals | Opens 4. Forwards 8. Confirmed 0. Corrected 3 |
| Withheld | `during the coal is not black` proposed assertion/positive, sun, none. Unverified |
| Frame | Present after the three corrections. Gone after one witness was revoked |
| Budget | Next open refused before load. Model opened: false |
| 10 patterns | 100 new exposures in 1,253 µs. Query 2,303 ns. Bucket 1. Catalog 10. Confirmed 50. Corrected 50 |
| 100 patterns | 900 new exposures in 9,936 µs. Query 2,171 ns. Ratio 94. Bucket 1. Catalog 100. Confirmed 450. Corrected 450 |
| 1,000 patterns | 9,000 new exposures in 107,886 µs. Query 2,191 ns. Ratio 100. Bucket 1. Catalog 1,000. Confirmed 4,500. Corrected 4,500 |
| Scale revision | The odd exposure kept the corrected entity. One revoked exposure left the pattern in place |
| Ledger | 1,196,069 bytes |
| Memory | Peak RSS 31,322,112 bytes. That is the process high-water mark, not the pattern list |
| Reload | Known, contradicted, injected, withheld, and revoked held. Bucket 1. Catalog 1,000. Checkpoint loaded: false. Neural opens 0 |

The confirmed and corrected counts on each band are the exposures added in that band, not a second pass over the earlier bands. Together they are 5,000 confirmed and 5,000 corrected. Those proposals were written by the harness. They are not 10,000 live neural predictions. The live reader was opened on four sentences.

Index time per new exposure stayed near 12 µs. Query time stayed near 2.2 µs while the catalog grew from 10 to 1,000. That clock is `by by by the e7 is a7 at c0`, repeated 1,000 times. It is not a mix of shapes. The ratio near 100 says that one lookup did not start walking the catalog. The 1,000 signatures are the ten function words `by`, `during`, `when`, `if`, `of`, `in`, `on`, `with`, `and`, and `how`, placed in three positions, with and without `not`. They show that an index of generated frames stays cheap. They do not show mastery of 1,000 meaningful constructions.

`quartz is not blue` is an assertion. The supplied feedback stored it as a question, with relation `query`. The check only required the polarity to change from positive to negative. The label was not checked against the sentence. Relation is not a field of the neural readout, so every correction supplies it.

Mode and polarity matched the supplied question on all three live sentences. The content did not. Sky, grass, and sun were not lamp, pine, and ember. None is not hot. The index result stands. These limits are its boundary. Nothing is promoted.














































