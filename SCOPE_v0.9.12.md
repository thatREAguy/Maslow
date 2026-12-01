# Maslow v0.9.12 — Broader role reading

**Status:** locked. Same 70,235 parameters. No second memory store.

The v0.9.11 reader stays in service. `breadth` trains a separate candidate.

Training accuracy is recorded on `train_accuracy_*`. Validation accuracy and validation loss come only from wording that was not used to train. That validation wording chooses the checkpoint. Held-out wording, including `coal appears not black by sunset`, does not.

A step that starts and then fails is still spent. A later failure does not replace an earlier committed checkpoint and does not hide it. It only refuses another attempt with the same strategy.

Sentences longer than 32 bytes are omitted, not truncated. Four `grass appears not …` lines do not fit.

A score is not a promotion.
