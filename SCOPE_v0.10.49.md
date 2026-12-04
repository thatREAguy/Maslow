# Maslow v0.10.49 — Stability

**Status:** measured on the training machine. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. Nothing is promoted. This is not a 99.4% result.

One supplied check changed. A frame that can take two relations is not read from the remaining relation when the other relation has no live exposure. A frame with only one relation is unchanged. This is not a discovered rule.

## Control

`mesh keeps heat` and `vent keeps heat` are the whole support for `sheds-heat`. Withdrawing both leaves `holds-heat` at 2. `cloak`, `tile`, `grate`, `pan`, and `stone` are not read as holding heat. `grate` is not read as shedding heat either. The hood path drops. `screen` becomes undetermined rather than refused. The same bytes do not restore the withdrawn support.

`cloak touches frost` is then added. It does not create either reading, and the hood path stays down. Restart keeps that invalidated ledger.

New documents restore the `sheds-heat` support. `grate` is read as shedding heat again, and `screen` is refused again. `cloak` now has both cues, so the hood path stays down. Withdrawing the frost documents removes the conflict. The hood path returns and is not stored.

First reads were 28. Second reads were 0. That is literal recall, not semantic accuracy. Neural forwards were 56. Restart forwards were 0. The heat rule is still supplied. A cue is still a correlation, not a cause. Source independence remains unresolved.

## Training machine

Release build finished in 57.87 seconds. The structural lines matched the sandbox at every phase. Withdrawing both `sheds-heat` exposures left `holds-heat` at 2 and removed `sheds-heat` from the associations. The heat projections disappeared, including `cloak`, `wool`, `felt`, `grate`, `mesh`, and `vent`. The hood path dropped. `screen` became undetermined. `cloak touches frost` added neither reading. Restoring the exposures brought `sheds-heat` back to 2 and refused `screen` again, while the frost cue kept the hood path down. Withdrawing that cue returned the path. Parameters stayed 70,235. Derived lines were not stored. Restart kept the invalidated ledger. Forwards at restart were 0.

The sixteen proposals were the same list as v0.10.47. The new files were not inbox sentences, so they did not add a neural reading. None used the file vocabulary: `grass|day|is not|white`, `sky|night|query|none`, `sky|day|is not|none`, `snow|unmapped-4|is|white`, `sky|night|is not|none`, `snow|night|is not|white`, `snow|night|query|white`, `snow|night|is not|none`, `snow|night|is|none`, `snow|day|is not|dark`, `snow|unmapped-4|query|white`, `grass|night|is not|none`, `grass|night|is not|blue`, `grass|night|is not|yellow`, `grass|unmapped-4|is|white`, and `snow|day|is|white`. Twelve of the 28 readings repeated one of those proposals. They stayed unverified and were not witnesses.

The contrast check is programmed. This run did not include the test suite. Nothing is promoted.
