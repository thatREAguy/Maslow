# Maslow v0.10.78 — The head noun

**Status:** run on the training machine. The protocol held. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. Nothing is promoted. This is not a 99.4% result. This is not autonomous learning. Step 4 is not completed.

`head` scored twelve clear sentences, twelve prenominal heads, and six trailing distractors. Seeds 7, 11, and 13 only shuffled the lesson. The sample is not 36 sentences. No parameter was added. The leading checkpoint was not written. Each candidate used 48 updates. Wall-clock time was 556 ms to 715 ms. The rejected proposal was checked and was not stored.

The first-word parser scored the clear sentences 12/12 and the prenominal heads 0/12. The head rule scored both of those 12/12, and it scored the distractors 0/6 because a trailing `then` splits the run and the rule abstains.

| Candidate | Clear entity | Head entity | Distractor entity | Head neural-full |
|---|---|---|---|---|
| Reference | 12, 12, 12 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 |
| Modifier | 6, 6, 6 | 6, 6, 5 | 2, 2, 3 | 3, 3, 2 |
| Avoid | 6, 5, 6 | 5, 5, 4 | 3, 3, 3 | 2, 2, 2 |
| Balanced | 6, 5, 6 | 5, 5, 5 | 4, 4, 4 | 5, 5, 5 |

The reference repeated the earlier result and then selected the adjective. On seed 7, `old pebble` was `old` at mass 0.98, and the other five bare frames did the same.

Seeing modifiers in the lesson is what moved the head entity off zero. The best head-entity count is 6/12, from the modifier candidate, not from the avoid loss. Adding the modifier span to the loss scored 5, 5, and 4. It beat the reference on 3 of 3 seeds only because the reference scored 0. It did not beat the modifier lesson, and it did not beat the head rule on any seed. The best neural full count on the twelve heads is 5/12, from the balanced candidate.

Every candidate that saw a modifier cut the clear-set entity score from 12/12 to 5/12 or 6/12. The clear neural-full count fell from 8 or 9 to 0, 1, or 2.

On the distractors the head rule scores 0 because it abstains. Balanced scored entity 4/6 and neural-full 2/6. Avoid scored entity 3/6 and neural-full 0/6. Being above an abstention is not a learned role. No candidate tied the head rule. No neural proposal was stored. Six heads against a rule that scores twelve is not role mastery. Nothing is promoted.
