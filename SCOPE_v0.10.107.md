# Maslow v0.10.107 — A warm recall, an open layout, a predicate stem

**Status:** implemented. Not yet run on the training machine. Not promoted. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. This is not a 99.4% result. This is not autonomous learning.

The command is `fit`. `promote` is unchanged. `fresh` is unchanged. `stem` is unchanged. No sentence is stored. The locked checkpoint is not written.

v0.10.106 measured a recall median of 2000 ns. The line required under 2000 ns, so it did not hold. This command does not change that line. It discards 200 asks, then takes the median of 1,000 asks. Its own line is at most 2,500 ns. A wider bound is not the old line passing.

`route` opens the file the weights describe. A header with no `b2q` tensor is one block. A header with `b2q` and a 64-row position table is the long side file. The locked file stays one block and 32 rows. `open` on that file is unchanged. Copying the side file over the locked checkpoint is not this command.

A word in the outcome slot that ends in `-ness` or `-ish` is the stem, whether or not the stem is in the color list. `pinkness` is `pink`. `witness` is not stripped. A word immediately after `is`, `looks`, `turns`, or `appears` is the predicate. If that word was chosen as the entity and a noun was chosen as the outcome, they are swapped. This is a ledger step in this command. It is not a new lesson row.

The same 22 sentences from v0.10.105 are scored again. That is not a new held-out. The 16 of 22 remains the count with no rule added. If the pointer never selects `pinkness`, the stem cannot repair that sentence.

The promotion gate still does not write the checkpoint. Three true lines and a wider bound are not a promotion. A programmed frame is not an acquired rule.

A local mechanism test checks the stem, the swap, the weight header, and that the locked bytes do not change. That test is not the training-machine result.
