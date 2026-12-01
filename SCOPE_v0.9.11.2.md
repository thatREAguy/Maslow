# Maslow v0.9.11.2 — Authorize, then read

**Status:** locked. No new transformer, parameter count, or memory store.

A reader turn is refused until the gate can pay for one checkpoint load and one forward. That check does not open the file. Training is refused until the learning budget can cover the step cap. The steps actually used are spent only after the partial checkpoint validates and commits.

One identity check, then one load. The load and the forward are both charged. A sentence longer than 32 bytes is refused before either. A negation, a question, or a sentence without the trained assertion cue is not stored.

`learn SENTENCE` and `serve SENTENCE` use that path. `serve` does not train. The probe `serve` command still measures the older byte checkpoint and is not this path.
