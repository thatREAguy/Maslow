# Maslow v0.10.130 — Loss apart from decoder

**Status:** implemented. Not yet run on the training machine. Not installed. Step 4 stays open. The parameter count stays 70,235. No parameter is added. The lexical set is not changed. This is not a 99.4% result. This is not autonomous learning.

`word` v0.10.129 changed the loss and the decoder together. The original eight were 4 of 8. That score is not the gate here.

| Arm | Loss | Operation decoder |
|---|---|---|
| A | slot | byte |
| B | slot | word |
| C | word | byte |
| D | word | word |

Three seeds. One lesson. One locked start. 200 steps. Seed 0 is the unshuffled lesson from v0.10.129. Arms A and B read one slot file. Arms C and D read one word file.

The 64-sentence suite and the sealed pairs both have to be exact before a candidate exists. The original eight are printed and do not open the gate. A word decoder uses one operation score for both poolings. That is not two readings of polarity. Nothing is installed unless every seed of one arm passes, and the contradiction runs first.
