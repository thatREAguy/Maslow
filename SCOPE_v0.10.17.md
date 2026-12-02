# Maslow v0.10.17 — Keep the evidence

**Status:** locked. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. No candidate is promoted. The v0.10.1 deployment targets are not achieved. This is not a 99.4% result.

**Starts after:** v0.10.16. A conflict used to change the standing and drop the disagreeing sentence. This command keeps that sentence.

Commands: `maslow.exe acquire`, `maslow.exe acquire-reload`, `maslow.exe acquire-cases`.

`acquire-cases` makes three isolated directories. It writes the external file before acquisition, then deletes the checkpoint before reload. Forwards on reload are 0.

| Evidence prepared before acquisition | Standing | Said after restart |
|---|---|---|
| Absent | Unverified | No |
| `sky is blue at day` | Consistent | Yes |
| `sky is green at day` | Contradicted | No |

The green sentence stays in the ledger. Changing the saved standing to `consistent` does not make it so. Reload calculates the standing from the retained evidence.

A later file can retract a claim it did not make. `retract sky is green at day` plus `sky is blue at day` restores the blue fact. The green record remains, marked retracted, and is not said.

`sky is blue at day` and `sky is dark at night` can both be consistent. They are not a contradiction. Two files are required before a color with no neural source is consistent. One file is not enough.

A renamed source is still rejected. An unmapped reading is still not stored. Both forwards are still reserved before the model opens.

A score is not a promotion.
