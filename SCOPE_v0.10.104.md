# Maslow v0.10.104 — A stem in the color list is the ledger word

**Status:** implemented. Not yet run on the training machine. Not promoted. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. This is not a 99.4% result. This is not autonomous learning.

The command is `stem`. `hold` is unchanged. No hold sentence is stored. A promotion gate is not this command.

v0.10.103 scored 15 of 21 on sentences the inspected suite did not contain. No rule was added in that command. This command adds four rules and scores those same sentences again. It is not a new held-out. The 15 of 21 remains the un-gamed count.

The color guard already runs on every clause. `brown` was not in the color list, so `brown|dusk|is|cedar` did not use it. This command treats `red`, `brown`, and `pale` as colors, with the eight colors already listed. A color that was chosen as the entity, and a noun that was chosen as the outcome, are swapped. The swap is a ledger step. It is not a new parameter.

`-ness` and `-ish` are stripped only when the stem is one of those colors. `redness` is `red`. `brownish` is `brown`. `darkness` stays `dark`. `witness`, `quartz`, and `sky` are not stripped.

`are` is read as `is`. Each noun before `are` keeps the predicate, so `both the reed and the pond are green by day` is two clauses. `because` keeps the clause before it and does not score the clause after it. When the entity is the noun after `at`, and the context is another noun, those two fields are swapped. `at frost` is the context. `at glen` is already the context on the sentences that matched, so those sentences are not the target of the swap.

The lesson is the color lesson. The step count stays 40 and 40. The side file stays 122,011 parameters. The inspected thirty and the original twenty are controls. They are not a pass condition. Reload does not open a checkpoint.

The promotion gate in `SCOPE_v0.10.99.md` is still not a command. These four rules are frames. The locked checkpoint is not written.

A local mechanism test checks the stem, the `at` swap, the `are` split, the `because` cut, and that the locked bytes do not change. That test is not the training-machine result.
