# Maslow v0.10.127 — Order crossed with cue weight

**Status:** ran on the training machine. Not closed. Not promoted. The locked checkpoint was not overwritten. The service file was not installed. Step 4 stays open. The parameter count stayed 70,235. No new loss term was added. No inference rule was added. This is not a 99.4% result. This is not autonomous learning.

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

Seed 0 used the same order for both curricula. A matched C at 43 of 64 and 43 of 64. B matched D at 55 of 64 and 54 of 64.

| Cell | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| A slot, existing | 43 and 43. Affirmative 18 of 32. Negative 23 of 32. | 46 and 44. Affirmative 16. Negative 27. Context copied the entity once. | 49 and 50. Affirmative 22. Negative 26. |
| B even, existing | 55 and 54. Affirmative 21 of 32. Negative 31 of 32. | 51 and 48. Affirmative 20. Negative 27. Context copied the entity once. | 50 and 48. Affirmative 23. Negative 22. Context copied the entity once. |
| C slot, paired | same as A | 54 and 54. Affirmative 24 of 32. Negative 28 of 32. | 54 and 55. Affirmative 22. Negative 30. |
| D even, paired | same as B | 43 and 44. Affirmative 20 of 32. Negative 21 of 32. | 45 and 48. Affirmative 16. Negative 29. |

The even loss raised the shared seed-0 order from 43 of 64 to 55 of 64. On the later seeds, keeping the pairs together raised the slot loss and lowered the even loss. Cell D was not the best cell. Its seed-0 score is the same training as cell B. The highest sum was cell C at seed 2, 55 of 64.

No context span copied the entity on the paired-order cells. On the existing order, `cod is white at berg` was read as `cod|cod|is|white` at seeds 1 and 2. The remaining misses are still mostly an affirmative color word taking the operation pointer, or `not` taking the outcome pointer. Admitted was 0. The contradiction test was not reached. The service file was not installed.
