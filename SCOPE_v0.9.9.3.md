# Maslow v0.9.9.3 — An equal vote for each operation

**Status:** locked. Command: `maslow.exe reader`. v0.9.9.2 stays the previous score. No new parameters.

Each training batch rotates through assertion, query, and negation. Over three batches, each operation is presented eight times. Queries are repeated. The corpus is not enlarged.

The checkpoint is the best macro-average of the three complete-record rates. A high negation count cannot hide a missed query. The final split still does not vote.

One prediction pass fills the raw field scores and the per-operation scores. A query that names a color, or an assertion or negation that names no color, is rejected. The raw head scores are still reported. Validation is still scored every step, so this run does not measure a cheaper schedule.

No fact is stored. v0.9.4.7 stays the leading reader.
