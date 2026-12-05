# Maslow v0.10.77 — Polarity beside assignment

**Status:** run on the training machine. The protocol held. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. Nothing is promoted. This is not a 99.4% result. This is not autonomous learning. Step 4 is not completed.

`polar` scored the twelve clear sentences. Seeds 7, 11, and 13 only shuffled the lesson. The sample is twelve sentences. No parameter was added. The leading checkpoint was not written. Each training used 48 updates. Wall-clock time was 590 ms to 693 ms. The rejected proposal was checked and was not stored.

The reference is masked weights with greedy assignment. Content roles were 12/12 for entity, context, and outcome on every seed. The neural relation was 8/12, 9/12, and 9/12, and the neural full count matched it. The structural reading of `is` and `not` was 12/12, so the structural full count was 12/12. That 12/12 uses the neural content assignment and a non-neural polarity. It is not a neural sentence. `above anchor` is false. The best neural full count is 9/12.

The guard returned empty on 4, 3, and 3 sentences. On seed 7 the four were negations, and the pointer had selected `is` on each of them. The guard refused to call that `is`. It did not recover `not`. The structural rule recovered `is not` because the word `not` is in the sentence.

| Set | Neural full, three seeds | What the misses were |
|---|---|---|
| Twelve clear sentences | 8, 9, 9 | Content was right. The pointer selected `is` where the sentence says `not`. |
| Six sentences with one adjective | 0, 0, 0 | Entity was 0/6. The pointer selected the adjective. |
| Six conventional reorderings | 0, 0, 0 | The relation was empty on all six. Structural full was 1, 1, and 2. |

The adjective sentences have four content words. Seed 7 selected `old` for `old pebble`, `red` for `red cedar`, and the same first word on the other four. Context and outcome were not reliable either. The 12/12 entity score on the twelve was the leftover span, not an entity role. The anchor rule also scores 0/6 on these sentences.

The conventional reorderings were not in the reference lesson. The operation pointer missed all six, on every seed. Entity was 4/6, which is the first word of that frame.

The mixed lesson had 36 rows, the same length as the standard lesson. Its greedy and joint scores were identical. Neural full on the twelve was 4, 3, and 2. It beat the reference on no seed. On the reorderings that the mixed lesson does contain, context was 6/6 and the neural relation was 6/6, the outcome was 3/6, and the full count was 3/6. The adjective sentences stayed at neural full 0/6. Joint did not separate from greedy.

No neural proposal was stored. Nine neural sentences against an anchor score of twelve is not role mastery, and the structural twelve is not a promotion. Nothing is promoted.
