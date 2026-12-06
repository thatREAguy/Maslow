# Maslow v0.10.100 — Two clauses, and a stop on the pronoun

**Status:** ran on the training machine. Not promoted. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. The side file is 122,011 parameters and is not in service. This is not a 99.4% result. This is not autonomous learning.

The command is `clause`. `stress` is unchanged. `probe` is unchanged. No stress sentence is stored. A contrastive sentence is not stored. A promotion gate is not this command.

v0.10.98 scored 9 of 29 on the thirty, and 0 of 8 where no lock fired. The nine hits were copula sentences whose subject stood immediately before the copula. A relative clause named `which` or `that`. An open sentence named the verb. Two clauses produced one pointer.

This command keeps that side file and adds three things. None is a new parameter. `that`, `which`, and `under` are closed, and so are the light verbs that took a role in the stress log: `takes`, `puts`, `wears`, `sits`, `holds`, `loses`, `lend`, `brings`, `keeps`, `leave`, and `settles`. `on`, `in`, and `at` were already closed. `quartz` and `blue` are not closed. A sentence with `and`, `but`, or `though` between two copulas is read as two clauses. A sentence with `that` or `which` before a copula is read as the relative clause and the main clause. At most two tuples are scored. A second fact is a match only when one of those tuples is that fact. Neither tuple is stored.

Phase 1 is the probe lesson. Phase 2 adds twelve contrastive sentences from the lexicon, not from the thirty: `sky that looks blue by day` and the same shape for grass, snow, sun, coal, night, clouds, and the three negations. The pronoun is not the entity span. The step count stays 40 and 40. The side file stays 122,011 parameters.

The control line reads the original twenty. The kept line reads the nine copula sentences that were exact on the stress run. Those counts are not a pass condition. Reload does not open a checkpoint.

A local mechanism test checks the split, that a simple copula stays one clause, and that the locked bytes do not change. That test is not the training-machine result.

The training machine trained the side file: 80 steps, 1971020 us, phase 2 rows 68, 122011 parameters. The locked reader stayed 70235 parameters and was not written. No stress sentence was stored. No contrastive sentence was stored. No neural proposal was admitted. Nothing was promoted. The control line on the original twenty was a ledger pointer of 20 of 20. The nine copula sentences from the stress run stayed exact, 9 of 9. `quartz` stayed open. `that`, `which`, `under`, `takes`, and `puts` stayed closed.

The thirty scored 17 of 29 exact. The eight new hits were the five relative clauses, `linen looks gray under clouds`, and the primary clause of the `and` sentence and the `but` sentence. `snow that looks white during the day stays cold` was `snow|day|is|white`. The same shape held for grass, sky, coal, and sun. The entity was the noun, not `that` or `which`. `under` was not the context. `clouds` was.

The second fact was 0 of 4. Two tuples were emitted, and the second gold was not one of them. `while the day lasts the grass is green and the sky is blue` was `grass|day|is|green` and `sky|abstain|is|blue`. The right clause lost `day`. `the sky is blue by day but the grass is not blue` was `sky|day|is|blue` and `grass|abstain|is not|blue`. The right clause lost `day`. `the sky which is blue by day turns dark at night` was `sky|day|is|blue` and `sky|night|abstain|dark`. The night tuple has the entity, the context, and the outcome, and the relation is `abstain` because `turns` is not a copula. `the snow is not green at dusk though white by day` stayed one tuple. `white by day` has no copula, so it was not split, and `snow|day|is|white` was not emitted.

Closing a light verb moved the pointer off the verb and did not land it on the noun and the adjective. `the sky takes on a blue tint in daylight` was `tint|day|abstain|sky`. `the sun puts on a yellow cast by day` was `cast|day|is|sun`. `white sits on the snow in daylight` was `white|day|is|snow`. `coal wears a black shade at night` was `shade|night|abstain|black`. `heat keeps the sun yellow by day` was `sun|day|is|heat`. `snow loses its green color during the day` was `snow|day|is|green`, not `is not`. `darkness settles over the night sky` was `sky|night|is|darkness`, not `dark`. `the day sky is neither gray nor green` was `sky|day|is|neither`. It did not assert gray or green, so the reject row held.

The promotion gate was not run. A second tuple is not a stored fact.
