# Maslow v0.10.73 — Word order

**Status:** run on the training machine. The protocol held. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. Nothing is promoted. This is not a 99.4% result. This is not autonomous learning. Step 4 is not completed.

`order` compared four side files with the locked checkpoint. Each arm ran 24 steps on seeds 7, 11, and 13. No parameter was added. The leading checkpoint was not written. The counts below are the three seeds together, so twelve clear sentences are thirty-six judgments.

The positional rule was fixed before the run. On the clear set it scored entity 6/12, context 0/12, relation 12/12, outcome 12/12, and full 0/12. On four sentences in the old frame it scored full 4/4.

| Arm | Entity | Context | Relation | Outcome | Full | Negation |
|---|---|---|---|---|---|---|
| Locked reader | 0/12 | 0/12 | 0/12 | 1/12 | 0/12 | 0/6 |
| Reference | 0/36 | 0/36 | 0/36 | 0/36 | 0/36 | 0/18 |
| Polarity only | 0/36 | 0/36 | 9/36 | 3/36 | 0/36 | 9/18 |
| Varied pool | 18/36 | 27/36 | 6/36 | 35/36 | 2/36 | 6/18 |
| Combined | 18/36 | 27/36 | 21/36 | 35/36 | 5/36 | 6/18 |

The reference arm, trained on the old lesson, scored full 10/24 on the old explicit frame and full 0/36 on the new orders. The old frame did not transfer.

The polarity arm left entity at 0/36, context at 0/36, and outcome at 3/36, which is the locked reader's 1/12 repeated across three seeds. The content weights stayed put. All nine relation hits were negation hits, so affirmative `is` scored 0/18. The isolated operation column learned a partial `not` bias. It did not learn both polarities.

The varied pool tied the positional rule on entity, 18/36 against 6/12. It beat that rule on context, 27/36 against 0/12. Outcome was 35/36, one miss from the positional 12/12. Relation was 6/36, and those six hits were all negations. The pool found the context and missed the polarity token that a scan for `is` or `not` finds every time.

The combined arm kept the varied entity, context, and outcome. Relation rose from 6/36 to 21/36. Negation stayed at 6/18, so the added relation hits were affirmative `is`: 15 of 18. Full sentences rose from 2/36 to 5/36. That is above the positional full of 0. It is not a reliable reconstruction.

The probe order was not in the lesson. The varied pool scored entity 6/12, context 0/12, outcome 12/12, and full 0/12. Outcome is the last word in both trained frames, and it was the last word in the probe. Context, which is not last, failed. Relation stayed empty on 12/12 because no polarity token was present. The untrained order was not reconstructed.

No neural proposal was stored. The reload did not open the reader. `above baseline true` means five full sentences against a baseline of zero. Nothing is promoted.
