# Maslow v0.10.126 — Shared order, split cue weight

**Status:** implemented. Not yet run on the training machine. Not closed. Not promoted. The locked checkpoint is not overwritten. Step 4 stays open. The parameter count stays 70,235. No inference rule is added. This is not a 99.4% result. This is not autonomous learning.

The v0.10.125 runs each saw 800 positive rows and 800 negative rows. That does not mean every individual sentence was seen equally once the order changed. This command uses one order for both arms, the current lesson, so the per-sentence exposure matches.

The slot arm keeps `nll + 8 cue + 4 not + avoid`. The even arm uses `nll + 8 cue + 2 is + 2 not + avoid`. The extra `is` term is applied only when the cue span is the word `is`, so a negative row is not given an `is` target. The decoder is unchanged. The architecture, the 200 steps, and the locked initialization stay.

The gate is a new suite: `ibex`, `coot`, `dace`, `lynx`, `pika`, `teal`, `loon`, and `oryx`. The earlier reserved suite and the original eight are printed, including a separate count of rows whose context span copies the entity. They are not the gate.

A candidate is installed only after the decoded tuple is retained, a restart reads it with no forward pass, and one contradiction blocks it. The service check, if it is reached, still decodes that file directly. It does not exercise the live route path. Whether the asymmetric cue weight causes the affirmative misses is not established.
