# Maslow v0.10.49 — Stability

**Status:** implemented. The sandbox test used an untrained checkpoint. The training machine has not pasted this run. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. Nothing is promoted. This is not a 99.4% result.

One supplied check changed. A frame that can take two relations is not read from the remaining relation when the other relation has no live exposure. A frame with only one relation is unchanged. This is not a discovered rule.

## Control

`mesh keeps heat` and `vent keeps heat` are the whole support for `sheds-heat`. Withdrawing both leaves `holds-heat` at 2. `cloak`, `tile`, `grate`, `pan`, and `stone` are not read as holding heat. `grate` is not read as shedding heat either. The hood path drops. `screen` becomes undetermined rather than refused. The same bytes do not restore the withdrawn support.

`cloak touches frost` is then added. It does not create either reading, and the hood path stays down. Restart keeps that invalidated ledger.

New documents restore the `sheds-heat` support. `grate` is read as shedding heat again, and `screen` is refused again. `cloak` now has both cues, so the hood path stays down. Withdrawing the frost documents removes the conflict. The hood path returns and is not stored.

First reads were 28. Second reads were 0. That is literal recall, not semantic accuracy. Neural forwards were 56. Restart forwards were 0. The heat rule is still supplied. A cue is still a correlation, not a cause. Source independence remains unresolved.
