# Maslow v0.10.100 — Two clauses, and a stop on the pronoun

**Status:** implemented. Not yet run on the training machine. Not promoted. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. This is not a 99.4% result. This is not autonomous learning.

The command is `clause`. `stress` is unchanged. `probe` is unchanged. No stress sentence is stored. A contrastive sentence is not stored. A promotion gate is not this command.

v0.10.98 scored 9 of 29 on the thirty, and 0 of 8 where no lock fired. The nine hits were copula sentences whose subject stood immediately before the copula. A relative clause named `which` or `that`. An open sentence named the verb. Two clauses produced one pointer.

This command keeps that side file and adds three things. None is a new parameter. `that`, `which`, and `under` are closed, and so are the light verbs that took a role in the stress log: `takes`, `puts`, `wears`, `sits`, `holds`, `loses`, `lend`, `brings`, `keeps`, `leave`, and `settles`. `on`, `in`, and `at` were already closed. `quartz` and `blue` are not closed. A sentence with `and`, `but`, or `though` between two copulas is read as two clauses. A sentence with `that` or `which` before a copula is read as the relative clause and the main clause. At most two tuples are scored. A second fact is a match only when one of those tuples is that fact. Neither tuple is stored.

Phase 1 is the probe lesson. Phase 2 adds twelve contrastive sentences from the lexicon, not from the thirty: `sky that looks blue by day` and the same shape for grass, snow, sun, coal, night, clouds, and the three negations. The pronoun is not the entity span. The step count stays 40 and 40. The side file stays 122,011 parameters.

The control line reads the original twenty. The kept line reads the nine copula sentences that were exact on the stress run. Those counts are not a pass condition. Reload does not open a checkpoint.

A local mechanism test checks the split, that a simple copula stays one clause, and that the locked bytes do not change. That test is not the training-machine result.
