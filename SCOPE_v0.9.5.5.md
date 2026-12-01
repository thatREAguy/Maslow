# Maslow v0.9.5.5 — A saved admission is not current evidence

**Status:** locked. No training. The transformer is unchanged.

A live request reads the current ledger and reconstructs from that record.

`request load` does not parse the saved sentence. It opens the ledger once and looks up each historically eligible key. The admission authorizes an answer only while that record is still `consistent`. A contradicted, invalid, unverified, or missing record is stale. The old admission file is not rewritten and it still does not store the sentence.

v0.9.4.7 stays the leading reader.
