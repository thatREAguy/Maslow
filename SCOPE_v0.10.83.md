# Maslow v0.10.83 — Where a reader is necessary

**Status:** run on the training machine. Not promoted. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. This is not a 99.4% result. This is not autonomous learning.

`need` froze the v0.10.82 extension. The route still answered 24 sentences with no neural call. The score file was read after the ledger was saved.

| Candidate | Training-machine result |
|---|---|
| Extension on the six reference abstentions | 6/6 |
| Neural entity on those six | 3/6. It said `mild`, `sour`, and `old` where the extension said `amber`, `cobalt`, and `pebble`. |
| Extension on the four ambiguous sentences | 0 correct, 2 wrong, 2 abstentions. It returned `peg` and `yew`. |
| Neural entity on those four | 1/4. It agreed with `peg` and `yew`. On the two abstentions it said `kit` and `warm`. |
| Extension, then neural | 7/10. The neural entity was used only where the extension abstained, and it filled 1 of those 2. |
| Would the neural entity have replaced a wrong extension | 0. The hybrid did not let it try. |

`peg is warm at bay` and `yew is bare at fen` were admitted. Both have two documents. Neither is the subject of the sentence that proposed it. The proposal `warm is warm at bay` had no second document, so the gate refused it. That is the one ungated line. One lone document, one contradiction, and one unrelated pair were refused. Nine gated facts reconstructed twice with the checkpoint closed.

The reader is necessary only where the extension abstains. On this run it filled one of those two gaps and selected an outcome word for the other. It did not beat the extension where the extension already answers, and it did not disagree with the extension where the extension is wrong. Nothing is promoted.
