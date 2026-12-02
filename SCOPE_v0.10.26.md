# Maslow v0.10.26 — Knowledge diversity

**Status:** locked. v0.10.20 remains the knowledge baseline. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. No candidate is promoted. This is not a 99.4% result.

**Starts after:** v0.10.25. Ten thousand template facts held. They were not diverse, and only one pair was contradicted.

Command: `maslow.exe diverse`. The reader is not opened.

The checks compare the whole answer, not whether an expected sentence merely appears inside it.

- `at dawn oak is hot` is the same fact as `oak is hot at dawn`. It does not become a second record.
- `oak seems hot when dawn` is not stored.
- `oak holds kettle`, `kettle blocks river`, and the chained sentence stay three facts. The chain is not inferred from the two shorter ones.
- Oak, river, bell, and `n0001` are contradicted at the same time. A compatible fact is still said. The conflict note comes from the entity index, not a scan of every record.
- `what is oak` returns both consistent facts, in full. `what is oak at market` is missing.
- `what hot does oak holds at dawn` answers `kettle` because both stored facts are consistent. It does not store a new fact. `what cold does oak holds at dawn` says nothing.
- One witness leaves `n0001` unverified. A second document makes it consistent. The same document with different spacing does not count. A shut witness then contradicts it.

Neural paraphrases are not scored. The five labeled sentences are not used. Unseen neural wording remains unmeasured.
