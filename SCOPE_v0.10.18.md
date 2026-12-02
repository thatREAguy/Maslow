# Maslow v0.10.18 — The same document is one source

**Status:** locked. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. No candidate is promoted. The v0.10.1 deployment targets are not achieved. This is not a 99.4% result.

**Starts after:** v0.10.17. An extra newline counted as a second source, and any file could retract a claim.

A document is hashed after blank lines and extra spaces are removed. `sky is dark at night` and the same line with a trailing newline are one source. The second copy does not promote the claim.

`retract ...` in a different file does nothing. Withdrawal requires the original document. The withdrawn claim stays in the ledger and stops competing. A neural fact that still has an agreeing document becomes consistent again.

Claims are judged by attribute family. Color conflicts with color. Temperature conflicts with temperature. Blue and open at the same time do not. Hot and cold do.

`acquire` loads the ledger if it is already there. `acquire-cases` reloads each of the three cases in a separate process, with the checkpoint deleted first. Forwards are 0.

A score is not a promotion.
