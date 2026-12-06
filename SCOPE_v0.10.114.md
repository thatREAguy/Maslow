# Maslow v0.10.114 — Validated weight contraction

**Status:** ran on the training machine. Not promoted. Nothing was stored. INT4 was not run. The locked checkpoint was not overwritten. This is not a 99.4% result. This is not autonomous learning.

This is phase 3 of the three locked in `ROADMAP_LOCK.md`. INT4 is not this command.

The command is `contract`. It scores the twenty route paraphrases with the clause and stem path on the locked 70,235-parameter file. It does not add a frame. It trains the 122,011-parameter side file only as the control on those same twenty. Nothing is stored.

The training machine scored the locked file at 15 of 20. The side file scored 20 of 20. The printed line was `second block earned true`. That line compares the whole long file with the locked file. It does not separate the second block from the 64-byte window. Nothing was promoted.

All five locked misses lose a gold word the 32-byte window does not contain whole. `green covers the grass in daylight` is 34 bytes and cuts `daylight` to `daylig`. `white is how snow looks by daylight` is 35 bytes and cuts it to `dayli`. `snow is not green during daylight` is 33 bytes and cuts it to `dayligh`, and that cut token took the entity slot. `the sun looks yellow during the day` is 35 bytes, so `day` is outside the window and the context is `abstain`. `gray is the color of an overcast sky` is 36 bytes, so `sky` is outside the window and the entity is `abstain`. This is not a clean ablation of the second block. INT4 was not run.
