# Maslow v0.9.5.4 — One read

**Status:** locked. No training. The transformer is unchanged.

`admit` reads the ledger once and keeps the validated value on the record. `reply` fills `{w} {e} is {v}` from that record. It does not parse the request again and it does not open the ledger again.

`request` admits the batch from one snapshot. A later write to the ledger cannot change those replies.

`request load` reads `maslow_v0953_request.json` only. It does not parse the saved sentences and it does not open the ledger. `reparses` is 0. The saved record still has no reconstructed sentence and no value field.

v0.9.4.7 stays the leading reader. This is not a new corpus and not a new model.
