# Maslow v0.10.114 — Validated weight contraction

**Status:** ran on the training machine. Not promoted. Nothing was stored. INT4 was not run. The locked checkpoint was not overwritten. This is not a 99.4% result. This is not autonomous learning.

This is phase 3 of the three locked in `ROADMAP_LOCK.md`. INT4 is not this command.

The command is `contract`. It scores the twenty route paraphrases with the clause and stem path on the locked 70,235-parameter file. It does not add a frame. It trains the 122,011-parameter side file only as the control on those same twenty. Nothing is stored.

The training machine scored the locked file at 15 of 20. The side file scored 20 of 20. The printed line was `second block earned true`. Nothing was promoted.

Three of the five locked misses are the word `daylight` cut by the 32-byte window: `daylig`, `dayligh`, and `dayli`. The roles around those cuts were otherwise the gold. The other two misses are `the sun looks yellow during the day`, which abstained on the context, and `gray is the color of an overcast sky`, which abstained on the entity. The 64-byte window is part of the 122,011-parameter file, so this run does not separate that window from the second block. INT4 was not run.
