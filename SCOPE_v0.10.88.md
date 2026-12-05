# Maslow v0.10.88 — Count an observation when it arrives

**Status:** implemented. Not yet run on the training machine. Not promoted. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. This is not a 99.4% result. This is not autonomous learning.

The command is `cause`. `when` is unchanged. The frozen extension does not move. The evidence gate stays at two documents.

`when` indexed every evidence file before the first sentence. This command does not. `examples/cause/journal.txt` is the clock. A document, a query and a clarification count only at the line that names them. The vote list starts empty. The eligible set starts empty.

The first query has no documents, so it is refused. One witness is not support. A second file with the same canonical text is rejected and does not become the second witness. A repeated clarification, including one with different spacing, does not add a vote. Two votes require two different sentences that name the same end.

The cues are `via` and `amid`. They are not in a table. The code does not know which end either one selects. The exposures decide. The candidate set is still only the two ends of the supported-noun list. A naming of the middle noun is not a vote and does not create a third position. The same end is then applied to sentences whose noun order and token position differ from the exposures. `elm` is licensed where the extension selects `ash`. `ash` is licensed where the extension selects `elm`. `rue` is licensed where the extension selects `amid`. A larger document count does not choose the noun.

On a sentence the rule does not yet cover, the reader may open. Its proposal is recorded and scored against the gold after admission. It is not compared with the extension in order to choose, and a proposal is not admitted while two nouns are supported. While a rule is held, a sentence of that cue does not open the reader. A contradictory naming drops that cue immediately and withdraws the nouns it licensed. The other cue stays. The next sentence of the dropped cue opens the reader again.

The acquisition walk and the restart are each timed. Restart loads no checkpoint. Forwards stay 0. The same files derive the remaining cue. The opposed nouns stay retracted.

No parameter is added. Nothing is promoted.

A local mechanism test on an untrained checkpoint checks the empty start, the rejected copy, the late cues, the relocated noun order, the separate proposal score, and the withdrawal. On that untrained checkpoint the reader proposed a word on every open. Some of those words were wrong, and the wrong words were not admitted. That checkpoint is not the locked reader. Its proposal counts and its timings are not the training-machine result.
