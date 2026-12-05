# Maslow v0.10.76 — Constrained binding

**Status:** run on the training machine. The protocol held. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. Nothing is promoted. This is not a 99.4% result. This is not autonomous learning. Step 4 is not completed.

`bind` scored the twelve clear sentences. Seeds 7, 11, and 13 only shuffled the lesson. The sample is twelve sentences. No parameter was added. The leading checkpoint was not written. Each training used 48 updates. Wall-clock time was 556 ms to 703 ms. The masked training was not slower than the unmasked training. Greedy, joint, and abstention reused the masked weights.

The anchor rule scored full 12/12 on the twelve and full 0/6 on the six sentences with no `at`. The best side file scored full 9/12. `above anchor` is false.

| View | Full, three seeds | Entity | Context |
|---|---|---|---|
| Pool | 3, 3, 3 | 7/12 | 9/12 |
| Mask-read | 4, 3, 4 | 9, 8, 9 | 9/12 |
| Mask-train | 0, 0, 0 | 4, 3, 4 | 10, 9, 10 |
| Mask-both | 6, 7, 7 | 10/12 | 12, 11, 12 |
| Greedy | 8, 9, 9 | 12/12 | 12/12 |
| Joint | 8, 9, 9 | 12/12 | 12/12 |
| Abstain | 6, 7, 6 | 9, 8, 9 correct, wrong 0 | 9/12 correct, wrong 0 |
| Mixed | 2, 2, 2 | 7/12 | 5/12 |

Mask-both repeated the v0.10.75 result. Its two seed-7 misses were `marsh/marsh/warm` at mass 0.87/0.98 and `cliff/cliff/mild` at mass 0.76/0.95. Context and outcome were already the right words. The entity pointer had copied the context.

Greedy and joint agreed on every one of the twelve, on every seed. Neither algorithm beat the other. Forcing the three content roles onto three distinct content words assigned the leftover word to the duplicate pointer. On these sentences that leftover was the entity, so entity and context reached 12/12. Outcome stayed 12/12. Relation stayed 8/12 or 9/12, and the full count matched the relation count. The remaining misses are the relation. This is not evidence that the entity pointer ranked the entity first. A sentence with a fourth content word was not in this line. On the six sentences with no `at`, joint stayed at full 0/6.

The readout mask is required. Masked training with an unmasked readout scored full 0/12 and dropped outcome to 2/12 or 3/12. An unmasked training with the mask only at readout beat the pool on two seeds and tied the third, at full 4, 3, and 4. That is below mask-both.

Abstention held the repeated spans, including the two confident collisions. Wrong entity and context assertions on the twelve fell to 0. Full sentences did not rise. Seed 13 fell from 7 to 6. One held context had mass 0.54, and one held entity had mass 0.49. The cutoffs were the pre-registered 0.50 and 0.15.

The mixed lesson scored full 2/12 and beat mask-both on no seed. On the outcome-first sentences the context and the relation were 6/6 and the outcome was 1/6, so full was 1/6. On the six sentences with no `at`, full was 0/6. No neural proposal was stored. Nine sentences against an anchor score of twelve is not role mastery. Nothing is promoted.
