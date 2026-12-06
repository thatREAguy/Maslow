# Maslow v0.10.125 — Polarity pairs

**Status:** implemented. Not yet run on the training machine. Not closed. Not promoted. The locked checkpoint is not overwritten. Step 4 stays open. The parameter count stays 70,235. No margin is added. This is not a 99.4% result. This is not autonomous learning.

The loss is the slot loss for every arm and every seed. One block. A 32-byte window. 200 steps. Each run starts from the locked file. No mask, frame, or word-specific correction is added. `granite`, `silver`, `dawn`, `moss`, `amber`, and `dusk` are not training rows and not test rows.

The current lesson already stores each negative sentence next to its positive. Seed 0 uses that order for both arms, so those two runs are the same curriculum. Seeds 1 and 2 keep the positive and negative counts equal. The existing arm breaks the pairs apart. The paired arm keeps each positive next to the sentence that differs only by polarity.

The reserved suite is `pike`, `wisp`, `clam`, `buck`, `fawn`, `mole`, `grub`, and `tern`. It is not the regression eight and not the previous fresh suite. A candidate is a run whose both readings match all eight reserved rows. The regression eight are printed and are not the gate. The fresh score is not an install gate.

If a candidate appears, the retained fact is the decoded tuple. After restart, that fact is read with no forward pass, one contradiction blocks it, and only then is the file copied. The service path has to reproduce the decoded tuple. If both arms qualify, the paired arm is the one copied.
