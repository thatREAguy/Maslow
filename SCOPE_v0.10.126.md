# Maslow v0.10.126 — Shared order, split cue weight

**Status:** ran on the training machine. Not closed. Not promoted. The locked checkpoint was not overwritten. The service file was not installed. Step 4 stays open. The parameter count stayed 70,235. No inference rule was added. This is not a 99.4% result. This is not autonomous learning.

The v0.10.125 runs each saw 800 positive rows and 800 negative rows. That does not mean every individual sentence was seen equally once the order changed. This command uses one order for both arms, the current lesson, so the per-sentence exposure matches.

The slot arm keeps `nll + 8 cue + 4 not + avoid`. The even arm uses `nll + 8 cue + 2 is + 2 not + avoid`. The extra `is` term is applied only when the cue span is the word `is`, so a negative row is not given an `is` target. The decoder is unchanged. The architecture, the 200 steps, and the locked initialization stay.

The gate is a new suite: `ibex`, `coot`, `dace`, `lynx`, `pika`, `teal`, `loon`, and `oryx`. The earlier reserved suite and the original eight are printed, including a separate count of rows whose context span copies the entity. They are not the gate.

A candidate is installed only after the decoded tuple is retained, a restart reads it with no forward pass, and one contradiction blocks it. The service check, if it is reached, still decodes that file directly. It does not exercise the live route path. Whether the asymmetric cue weight causes the affirmative misses is not established.

Both arms saw the same order: 800 positive rows and 800 negative rows. No context span copied the entity on the new suite, the reserved suite, or the original eight.

The slot arm matched its earlier seed-0 scores. The new suite was 4 of 8 and 4 of 8, affirmative 1 of 4, negative 3 of 4. `pika` put the outcome on `not`, 0.7489 over `blue` 0.2248. The reserved suite was 7 of 8 and 5 of 8. The original eight were 6 of 8 and 6 of 8.

The even arm scored the new suite at 6 of 8 and 6 of 8, affirmative 2 of 4, negative 4 of 4. `ibex` moved onto `is`, 0.6902 over `gray` 0.2509. `pika` moved onto `blue`, 0.7837 over `not` 0.1293. `coot` stayed on `green`, 0.9055 over `is` 0.0559. `dace` stayed on `white`, 0.7521 over `at` 0.1528.

On the original eight, which were not the gate, the even arm scored 8 of 8 and 8 of 8. `kelp` landed on `is`, 0.7657 over `green` 0.2195. `puck` landed on `black`, 0.8075 over `not` 0.1722. On the reserved suite the mean fell from 7 of 8 to 6 of 8 and the sum rose from 5 of 8 to 6 of 8. `buck` had been exact and became `buck|rim|is|at`. Its outcome sum was `at` 0.7143 over `dark` 0.2851. That is not an entity-context copy.

Admitted was 0. The contradiction test was not reached. The service file was not installed.
