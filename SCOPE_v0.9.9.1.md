# Maslow v0.9.9.1 — A validation label must be trained

**Status:** locked. Command: `maslow.exe reader`. v0.9.9 is a negative result, not a reader.

v0.9.9 put every sunset sentence in validation. The context label never occurred in training, so complete-record validation stayed at the first step and early stopping halted the run. The protocol also failed because `maslow_v095_facts.json` already existed. The run did not write it.

Validation is now one unseen wording form. Day, night, clouds, and sunset all occur in training. The held-out forms stay out of the seed choice. An existing ledger must be unchanged, not absent.

No new parameters. No stored facts. v0.9.4.7 stays the leading reader.
