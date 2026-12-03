# Maslow v0.10.29 — Field scores

**Status:** locked and implemented. v0.10.28 remains the measured route run: unseen paraphrases scored 1/20, and the matching sentence was not printed. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. No candidate is promoted. This is not a 99.4% result.

**Starts after:** the measured v0.10.28 route run.

Command: `maslow.exe fieldscore`.

The same 100 inputs are used. Their order is shuffled with seed `91028`, so a structural query can sit between neural readings. The expected fields are still written in the source. The admission decision does not read them.

- A sentence with no closed-vocabulary content word does not open the reader. The 20 unknown inputs are in that set.
- Each paraphrase loads the checkpoint, reads once, and unloads before the next input. A structural answer is refused if the reader is still resident.
- Every predicted entity, context, relation, and outcome is printed beside the expected fields and the confidence.
- Admission requires a mapped reading whose lowest field confidence is at least 0.90. That threshold was fixed before this run. A match is not required to admit, and a match is not enough to admit.
- An admitted reading stays unverified. It is not said.
- Reload must find every admitted reading and must not find a paraphrase that was not admitted. The checkpoint is absent. Forwards are 0.

Confidence is the lowest softmax peak among operation, entity, relation, context, and outcome. Operation is the field that chooses assertion, question, or negation. It is not a witness. A document hash is still not an independent witness. A count is not a promotion.

## Measured

Live run on the trained v0.9.4.7 checkpoint, after `8eecb9a`. 113 library tests, 2 restart tests, 12 allocation tests, and the scale test passed. The command did not pass. The reader file was not replaced. Reload was not claimed.

Seed 91028. First neural input at position 1. Last structural input at position 96. The reader was not resident during a structural answer. Unknown inputs skipped 20. Loads 20. Unloads 20. Forwards 40. Parameters 70235.

| Check | Result |
|---|---|
| Structural semantic | 60/60 |
| Explicit refusals | 14 |
| Missing answers | 24 |
| Entity | 19/20 |
| Context | 9/20 |
| Relation | 6/20 |
| Outcome | 10/20 |
| Exact paraphrase | 1/20 |
| Withheld | 16 |
| Admitted | 4 |
| False admissions | 4 |

The one exact reading was `the day sky is not gray` to `sky|day|is not|gray`, at confidence 0.728. The 0.90 rule withheld it.

The four admissions were all wrong. Each was confident and mapped:

| Sentence | Predicted | Expected | Confidence |
|---|---|---|---|
| snow is not green during daylight | snow, clouds, is not, green | snow, day, is not, green | 0.997 |
| daylight grass is not blue | grass, night, is not, blue | grass, day, is not, blue | 0.981 |
| the daylight snow is white | snow, night, is not, white | snow, day, is, white | 0.968 |
| daylight sky is not gray | sky, night, is not, gray | sky, day, is not, gray | 0.979 |

The repeated miss is context: day was read as night or clouds. A positive sentence was also read as `is not`. High confidence did not mean a correct field. The threshold admitted errors and withheld the correct reading.

The ledger was written before that failure was checked, so those four wrong readings exist as unverified records in the field-score directory. They were not reloaded and they were not promoted.

## Correction

The measured confidence above did not include the operation peak. That peak is the one that distinguishes an assertion from a negation or a question. The minimum now includes it. A unit test holds a 0.40 operation peak against four 0.99 field peaks and checks that the confidence is 0.40, below the 0.90 admission line. This has not been run against the trained reader. It does not explain the context misses.


