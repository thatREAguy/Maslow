# Maslow v0.10.129 — One score per word

**Status:** ran on the training machine. Not closed. Not installed. Step 4 stays open. The parameter count stays 70,235. No parameter was added. No stop list was added. No copula bias was added. This is not a 99.4% result. This is not autonomous learning.

The operation row is one score per word. Exposure was 800 positive and 800 negative. Both decoders agreed.

| Set | Mean | Sum |
|---|---|---|
| Original eight | 4 of 8 | 4 of 8 |
| 64-sentence suite | 53 of 64 | 53 of 64 |
| Sealed pairs | 17 of 32 | 17 of 32 |

The four affirmative rows matched, including `kelp is green at cove`. The operation word was `is`. The four negative rows missed. `wren`, `vole`, and `moth` put the operation on `is`, so the relation was `is` and the color stayed in the outcome slot. `puck` put the operation on `not`, and the outcome slot was `not` instead of `black`.

Documents applied false. Admitted 0. Contradiction not reached. Service file not installed. The 64-sentence score is not a paired comparison with v0.10.127. That run used a different lesson. The sealed 17 of 32 is below the best prior 200-step holdout, 27 of 32, and the lessons differ.
