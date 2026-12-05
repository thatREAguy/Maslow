# Maslow v0.10.82 — The score is late

**Status:** run on the training machine. The protocol held. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. Nothing is promoted. This is not a 99.4% result. This is not autonomous learning. Step 4 is not completed.

`repeat` kept the v0.10.81 route. Seeds 7, 11, and 13 each answered 24 sentences with the frozen rule and called the fallback on 6 abstentions. The side reader trained for 48 updates, 760 ms. No parameter was added. The leading checkpoint was not written. Locked forwards were 0. The score file was read after the ledger was saved.

The six reads:

| Sentence | Neural entity | Extension entity | Admitted |
|---|---|---|---|
| dry flint is bare at grove then | flint | flint | yes |
| soft linen is pale at ridge then | linen | linen | yes |
| dark amber is mild at cliff then | mild | amber | no |
| red cedar is damp at inlet then | cedar | cedar | yes |
| cobalt is sour at heath then | sour | cobalt | no |
| old pebble is warm at marsh then | old | pebble | no |

The extension entity was 6/6. The neural entity was 3/6. Neural above the extension was false. The three admitted facts are the three the neural entity got right, and the extension got those three as well. The neural reader did not select an entity the extension missed. Amber's entity was the outcome `mild`. Cobalt's entity was the outcome `sour`. Pebble's entity was the modifier `old`.

One document was refused. One contradicted pair was refused. One unrelated pair matched nothing. No entity name was excluded by the matcher.

The reload asked the three admitted facts twice, 6 reconstructions, with the checkpoint closed. One witness of one fact was withdrawn. The other two facts stayed. A different document restored the withdrawn fact. Forwards were 0.

The lifecycle held. The neural entity did not beat the trailing-word extension. Nothing is promoted.
