# Maslow v0.10.90 — Ask whether validated spans move an unfamiliar reading

**Status:** implemented. Not yet run on the training machine. Not promoted. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. This is not a 99.4% result. This is not autonomous learning.

The command is `nerve`. `space` is unchanged. `cause` is unchanged. The frozen extension does not move. The evidence gate stays at two documents.

On v0.10.88 the locked reader proposed a wrong word on all five opens. On v0.10.89 it proposed a wrong word on all seven. None of those words was admitted, and none of them wrote the index. Storing a fact is not teaching the reader. This command separates those two questions. A lesson span comes from two documents. It does not come from the reader. The locked reader is scored before those documents are stored, and it is scored again after they are stored. If a proposal moves, the ledger changed the reading, and the command fails. A same-size side file may then train on the lesson spans. That file is not the leading reader. Improvement is printed. It is not a pass condition.

The lesson is seven sentences. `ann is warm at bay`, `fig is pale at lip`, `kit is bare at fen`, `gem is dark at rim`, and `solo is calm at pier` are assertions. `pip is dark at rim` is the same relation as `gem`, with a second entity. `yew is not pale at lip` is a validated negation, and it is stored as `is not`. Each of those facts has two canonical documents. `brass is warm at quay` and a spaced copy of that sentence are one canonical document. One witness is not a lesson.

The held-out sentences are not training rows. Their content words, other than `is`, `at`, and `not`, do not appear in the lesson. Every sentence fits the 32-byte window. `oak is cool at glen` and `ivy is firm at dock` keep the lesson order. `is cool at glen oak` moves the entity. `cow is not firm at dock` is a negation. Those four are the denominator. `elm upon ash is damp at wick` is printed and is not scored. It has no gold entity. The labeled held-out facts also have two documents. They are not stored. `brass` is not stored.

The pointer is the masked greedy assignment. A proposed word must be a slice of the sentence. The side update is 24 steps, with that same mask, and with exclusivity on entity, context, and outcome mass that lands on one word. The backbone may receive a gradient. The parameter count stays 70,235. The checkpoint bytes are compared before and after. A changed checkpoint fails the command. The locked reader is scored once more after the side file is written. If a proposal moved, the command fails. A neural proposal is not admitted.

The line named relation counts a match only when relation, context, and outcome all agree. Entity is a separate count. The unlabeled sentence is in neither count. The command prints whether the side entity count is higher than the locked count, and whether the side relationship count is higher. Neither has to be true. Reload does not open a checkpoint. It reconstructs every lesson fact, including `yew is not pale at lip`, and it does not reconstruct `oak`.

No parameter is added. Nothing is promoted.

A local mechanism test on an untrained checkpoint checks that the checkpoint bytes do not change, that a held-out word is not in the lesson, that one witness is not a lesson, that storing the lesson does not change a proposal, and that the side file exists at the same size. That checkpoint is not the locked reader. Its proposal counts and its timings are not the training-machine result.
