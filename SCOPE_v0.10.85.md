# Maslow v0.10.85 — Keep the resolution, not only the noun

**Status:** ran on the training machine. Not promoted. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. This is not a 99.4% result. This is not autonomous learning.

The command is `habit`. `adapt` remains the v0.10.31 command. The frozen extension does not move. The evidence gate stays at two documents. `peg` still has more documents than `ann`, and the larger count does not choose the noun.

A sentence with two supported nouns is still held until one of those nouns is named. The naming has to be a word in the sentence, and the fact still needs two documents. `brass` is not a subject. One exposure is not a pattern: `pebble` is not a vote when it is the only supported noun in its sentence.

Where every corrected exposure with two supported nouns names the leftmost of those nouns, and there are at least two such exposures, the pattern is `leftmost`. The pattern is derived again from the clarification files. It is not written down as a rule and it is not a stored noun. A second naming of the other supported noun blocks that pattern. That block is not saved.

The pattern is not applied to the regression ledger. It is applied only to unseen transfer sentences, and that application does not open the reader. A transfer sentence uses new nouns, so the pattern is not a memorized entity. Two clarifications that name different nouns in one held-out sentence block that sentence only. A sentence the pattern does not cover still opens the reader. The score is read after admission.

Restart loads no checkpoint. Forwards stay 0. The same clarification files derive the pattern again, and the admitted facts are reconstructed from the ledger. Withdrawing source clarifications until fewer than two votes remain drops the pattern. The transfer facts that the pattern admitted are withdrawn with the capabilities returned at admission. The regression facts stay.

No parameter is added. Nothing is promoted.

The training machine reported: pattern `leftmost`, votes 4, conflicted 0. A contradictory naming blocked it. `peg` had 4 documents and `ann` had 2. The larger count was not selected. Two unseen sentences transferred (`elm`, `nib`) with the reader closed. One conflict admitted nothing. One uncovered sentence opened the reader and was not grounded. Held-out forwards were 4 before the pattern and 1 after. Evidenced but wrong was 0. The gate stayed at two documents. Reload reconstructed both transfers at votes 4, then votes fell to 1 and both transfers were missing. Forwards on reload were 0. The checkpoint bytes did not change. Fallback updates were 48, wall 790 ms. The only pattern the command can name is `leftmost`.

A local mechanism test on an untrained checkpoint passed the same checks. That test is not the locked reader. The training-machine lines above are the locked-reader result. They are not a promotion.