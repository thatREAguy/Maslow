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

Confidence is the lowest softmax peak among entity, relation, context, and outcome. It is not a witness. A document hash is still not an independent witness. A count is not a promotion.
