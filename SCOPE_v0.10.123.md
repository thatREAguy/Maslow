# Maslow v0.10.123 — Operation-margin ablation

**Status:** implemented. Not yet run on the training machine. Not closed. Not promoted. The locked checkpoint is not overwritten. Step 4 stays open. The parameter count stays 70,235. This is not a 99.4% result. This is not autonomous learning.

Structural retention was demonstrated at v0.10.121: six matched rows were retained, and one contradiction blocked each of them. That is not step 4. v0.10.120 stays mean 6 of 8 and sum 6 of 8. v0.10.122 stays mean 5 of 8 and sum 5 of 8.

The slot loss is unchanged: pointer loss, the operation cue at weight 8, the extra cue on `not` at weight 4, and the outcome mass trained off the word `not`. The only added term is the operation margin, at weight 1. The outcome margin from v0.10.122 is not in this loss. No parameter is added.

The original eight sentences are the regression suite. A second eight, `newt` through `dove`, is scored and not stored. It is not in the lesson and not in the regression suite. It is not an install gate.

The service file is copied only after the reload contradiction test passes. A candidate is not installed first. v0.10.122 installed before that test; that order is corrected for a later run of `seal`, and it did not install on the recorded run because the path was not closed.
