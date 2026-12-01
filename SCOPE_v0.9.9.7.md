# Maslow v0.9.9.7 — One frame, a held-out cue

**Status:** locked. Command: `maslow.exe reader`. v0.9.9.6 stays the previous score. No new parameters.

An assertion and a negation use `{entity} {cue} {value} {context}`. A query uses `{cue} {entity} {context}`. Training, validation, and the held-out split change the cue word and nothing else.

The refusal still uses the sentence and the prediction, not the label. Validation stays on the ten-step interval. A kept record can still be wrong. v0.9.4.7 stays the leading reader.
