# Maslow v0.10.81 — The entity completes the proposal

**Status:** run on the training machine. The protocol held. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. Nothing is promoted. This is not a 99.4% result. This is not autonomous learning. Step 4 is not completed.

`whole` shuffled the thirty sentences on seeds 7, 11, and 13. All three kept the prenominal rule on 24 sentences and the fallback on 6. The side reader trained for 48 updates, 761 ms. No parameter was added. The leading checkpoint was not written. Locked forwards were 0.

The six reads:

| Sentence | Neural entity, context, relation, outcome | Composed | Witness |
|---|---|---|---|
| old pebble is warm at marsh then | old, pebble, is, warm | old is warm at marsh | no |
| red cedar is damp at inlet then | cedar, then, is, inlet | cedar is damp at inlet | yes |
| dry flint is bare at grove then | flint, grove, is, bare | flint is bare at grove | no |
| dark amber is mild at cliff then | mild, cliff, is, amber | mild is mild at cliff | no |
| soft linen is pale at ridge then | linen, ridge, is, pale | linen is pale at ridge | no |
| cobalt is sour at heath then | sour, heath, is, then | sour is sour at heath | no |

The neural four fields were right on 2 of 6, flint and linen. The entity was right on 3 of 6: cedar, flint, and linen. Flint and linen had no witness, so they were not admitted. Cedar's neural context was `then` and its neural outcome was `inlet`. Those two fields were not used. The composed fact used the fallback's entity and the rule's anchors, it matched the two cedar documents, and it was admitted. Pebble was not admitted because the entity was `old`. The decoy was not admitted.

The reload reconstructed the one admitted fact. It did not load the checkpoint. Forwards were 0.

One witnessed entity completed one fact. The anchors did not choose that entity, and they did not rescue pebble. The neural four-field read of the admitted sentence was not itself complete. Nothing is promoted.
