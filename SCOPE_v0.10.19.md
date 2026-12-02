# Maslow v0.10.19 — One fact, one ledger

**Status:** locked. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. No candidate is promoted. The v0.10.1 deployment targets are not achieved. This is not a 99.4% result.

**Starts after:** v0.10.18. The three cases each had their own ledger. This command keeps one.

Command: `maslow.exe acquire-life`.

Seven processes share `maslow_v0119_life/maslow_v0119_ledger.json`. The checkpoint is deleted after the reading. Later processes do not open it.

| Step | Operation | Standing | Said | Forwards |
|---|---|---|---|---|
| 1 | Neural observation of `day sky is blue` | Unverified | No | 2 |
| 2 | Supporting document `sky is blue at day` | Consistent | Yes | 0 |
| 3 | Restart | Consistent | Yes | 0 |
| 4 | Contradicting document `sky is green at day` | Contradicted | No | 0 |
| 5 | Restart | Contradicted | No | 0 |
| 6 | The contradicting document withdraws itself | Consistent | Yes | 0 |
| 7 | Restart, checkpoint absent | Consistent | Yes | 0 |

The same supporting sentence with the newline removed is not a second source. A different file that says `retract` does not withdraw the green claim. Blue and green conflict because they are one attribute family. Blue and open would not.

A score is not a promotion.
