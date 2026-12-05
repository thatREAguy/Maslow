# Maslow v0.10.75 — Pointer constraints

**Status:** run on the training machine. The protocol held. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. Nothing is promoted. This is not a 99.4% result. This is not autonomous learning. Step 4 is not completed.

`bound` scored the twelve clear sentences. The command is not `roles` and it is not `assign`. Seeds 7, 11, and 13 only shuffled the lesson. The sample is twelve sentences. No parameter was added. The leading checkpoint was not written. Every arm used 48 updates. Wall-clock time was 560 ms to 891 ms. The seed changed the time more than the constraint did.

The anchor rule scored full 12/12. The best side file scored full 7/12. `above anchor` is false.

| Arm | Full, three seeds | Apart full | Beats the control |
|---|---|---|---|
| Control | 3, 3, 3 | 0, 0, 0 | |
| Mask | 6, 7, 7 | 0, 0, 0 | 3 of 3 |
| Exclusive | 5, 4, 5 | 0, 0, 0 | 3 of 3 |
| Relocated | 2, 2, 2 | 2, 2, 2 | 0 of 3 |
| Combined | 2, 2, 2 | 3, 3, 3 | 0 of 3 |

The control repeated the v0.10.74 pool: entity 7/12, context 9/12, relation 8/12, outcome 12/12. Its misses were an entity on `at`, or both content pointers on one word.

The mask is the gain. Context reached 12/12, 11/12, and 12/12. Entity reached 10/12 on every seed. Relation stayed at 8/12 or 9/12. Outcome stayed at 12/12. The two remaining misses on seed 7 were `marsh/marsh/warm` and `cliff/cliff/mild`: the function word was gone, and the two content pointers collapsed onto the context. The outcome-first sentences stayed at 0/6.

Exclusivity also beat the control, and it beat it by less. Seed 7 still put the entity on `at` in four misses, and it put the outcome on `not` once. Forbidding a repeated word pushed the loser onto a function word. Outcome fell to 11/12.

Moving the outcome in the lesson lowered the clear sentences to full 2/12. On the six outcome-first sentences the context and the relation were 6/6, because those cues did not move, and the outcome was 3/6. Full reconstructions there were 2/6. The role did not transfer.

The combined arm scored the same full 2/12 as the relocated arm. The mask's gain did not survive that lesson. Mask plus exclusivity, without the relocated lesson, was not run. That cell is still open. No neural proposal was stored. Seven sentences against an anchor score of twelve is not role mastery. Nothing is promoted.
