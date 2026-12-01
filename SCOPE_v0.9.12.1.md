# Maslow v0.9.12.1 — Local reader, existing operation cue

**Status:** locked. Same 70,235 parameters. No second memory store.

Command: `maslow.exe localcue`.

The v0.9.11 reader stays in service. The v0.9.12 candidate stays on disk. This command writes only `maslow_v09121_*`.

The reader is the v0.9.4.7 local configuration: entity, context, and value read one word; the operation register stays on the contextual state. `loss_operation` trains the existing operation pointer on the template's literal cue. The v0.9.4.8 local operation register is not restored.

Training, validation, and held-out each contain assertions, negations, and questions. Validation wording chooses the seed. Held-out wording, including `coal appears not black by sunset`, does not. Sentences longer than 32 bytes are omitted, not truncated.

The reported field scores are measured after the chosen checkpoint is restored. A training maximum from another step is not that score.

A later failure does not replace an earlier committed checkpoint. A score is not a promotion.
