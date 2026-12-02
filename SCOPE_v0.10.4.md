# Maslow v0.10.4 — Context chooses the fact

**Status:** locked. v0.9.4.7 remains the sole leading neural reader. No candidate is promoted. The v0.10.1 deployment targets are not achieved. This is not a 99.4% result.

**Starts after:** v0.10.3. That lock kept `dawn` in the rebuilt sentence. The ledger still had one slot per entity, so a second fact about oak could not be retrieved.

Command: `maslow.exe foundation`.

The seeded facts are `oak is hot at dawn` and `oak is cold at frost`. They are different identities. A query uses the context:

- `what is oak at dawn` returns `oak is hot at dawn`.
- `what is oak at frost` returns `oak is cold at frost`.
- `what is oak` returns both qualified facts. It does not collapse them into one unconditional sentence.
- `what is oak at market` is missing knowledge. It is not a stored fact and it does not load the reader.

The canonical space is 3,705 sentences: the previous 3,685, plus `what is {entity} at {context}`. The 70,235 peak remains a reservation. The reader is not loaded.

A score is not a promotion.
