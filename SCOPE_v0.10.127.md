# Maslow v0.10.127 — Order crossed with cue weight

**Status:** implemented. Not yet run on the training machine. Not closed. Not promoted. The locked checkpoint is not overwritten. Step 4 stays open. The parameter count stays 70,235. No new loss term is added. No inference rule is added. This is not a 99.4% result. This is not autonomous learning.

`paired` changed the order. `even` changed the cue weights. They have not been crossed. This command trains four cells from the same locked file, for 200 steps, at seeds 0, 1, and 2:

| Cell | Loss | Order |
|---|---|---|
| A | slot: nll + 8 cue + 4 not + avoid | existing |
| B | even: nll + 8 cue + 2 is + 2 not + avoid | existing |
| C | slot | paired |
| D | even | paired |

Seed 0 keeps the current lesson for both orders, so A matches C and B matches D at that seed if the run is controlled. Later seeds keep each polarity pair together only in the paired order. Every cell sees 800 positive rows and 800 negative rows.

The suite has 64 sentences that were not in the lesson or in the earlier eight-sentence sets. 32 are affirmative and 32 are negative. Each outcome word appears in both polarities. An eight-sentence score is not printed and is not the gate. Exact rows are counted. Misses are printed.

A file is installed only when every seed of cell D is exact on both readings, the decoded tuples are retained, and a contradiction blocks each of them. One seed is not enough. The service check, if it is reached, still decodes that file directly.
