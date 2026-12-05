# Maslow v0.10.73 — Word order

**Status:** implemented. The training machine has not pasted this run. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. Nothing is promoted. This is not a 99.4% result. This is not autonomous learning.

`order` compares four side files with the locked checkpoint and the same 24 steps. Seeds are 7, 11, and 13. The lesson order is the only thing that changes between seeds. No parameter is added. The leading checkpoint is not written.

| Arm | Training | Frozen |
|---|---|---|
| Reference | The v0.10.72 lesson, word pool | The locked reader |
| Polarity | The operation query only, on the varied sentences | Backbone, every other tensor, and the other four role rows |
| Varied | Word pool on the new orders | The locked reader |
| Combined | Varied pool, then the operation query only | Content weights during the second stage |

The positional rule is fixed. If the sentence contains `is` or `not`, the first word is the entity, the last word is the context, and the next word is the outcome. If it contains neither, the second word is the entity, the first word is the outcome, and the last word is the context.

The clear set is twelve sentences in two orders: `at {context} {entity} is {outcome}` and `{entity} at {context} is not {outcome}`. The words are not in the v0.10.72 lesson or score. On that set the positional rule scores entity 6/12, context 0/12, relation 12/12, outcome 12/12, and full 0/12. Four canonical sentences of the old frame score full 4/4, which checks that the rule itself is intact. Four probe sentences use an order that is not in the varied lesson. They are reported and they are not the line.

`above baseline` is true only when the best arm's full-sentence total, across the three seeds, is above that positional full of 0. A full sentence above zero is not role mastery. The field counts are the measurement. Polarity isolation requires the content weights to stay put. Negation movement is reported separately. A rejected proposal is not a target. The score does not admit a fact. Two external documents still make `n9001 is hot at dawn` consistent without the reader.
