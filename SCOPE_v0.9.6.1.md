# Maslow v0.9.6.1 — Surface protocol, no second reconstruction path

**Status:** locked. No training. No new parser. No new parameters. The v0.9.5.7 request path stays as it is.

`reply` and `maslow reconstruct` are removed. They duplicated the request path. `request` remains the only sentence pipeline. `reply_built` remains the formatter, and it still shares one reconstruction per key.

`surfaces` prints PASS only when the ledger is unchanged, every record is counted once, a refused record adds no sentence, and the validation count came from the existing templates. A broken count prints FAIL.

v0.9.4.7 stays the leading reader. Known structure is not put back into weights.
