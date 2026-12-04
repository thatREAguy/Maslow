# Maslow v0.10.53 — Contradiction-aware induction

**Status:** implemented. The training machine has not pasted this run. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. The reader is not opened. The v0.10.51 search is unchanged. The v0.10.52 benchmark is unchanged. Nothing is promoted. This is not a 99.4% result.

`is` and `is not` oppose each other when the entity, context, and outcome are the same. That check runs before discovery and again when a rule is applied. A contradicted fact is left out of the frozen search. An explicit negation blocks the contradictory prediction. Withdrawing the negation puts the fact back.

## Control

`n0401` and `n0402` support `hot at dawn` and `shut at frost`, predicting `open at market`. `cold at storm` is not kept. `n0408` also looks like support for a second rule, but `n0408 is not cold at dawn` removes that premise. The second rule is not found.

`n0410` is predicted. `n0411 is not open at market` blocks its prediction. `n0412 is not hot at dawn` blocks its premise. `n0413` is only a partial. `n0415` is shut at market, so the frozen search already refuses it. `n0414` is not predicted while the second rule is absent.

Withdrawing the two evaluation negations predicts `n0410`, `n0411`, and `n0412`. The same bytes do not return. Withdrawing `n0408 is not cold at dawn` lets the second rule form. `n0414 is shut at storm` is then predicted. The evaluation negations are still in force on that pass, so `n0411` and `n0412` stay refused. Restart recomputes both ledgers. Forwards were 0. No rule document was stored. Predictions were not stored.

`blind` still reports the two incorrect `is not` predictions. This command does not change that search. The opposition pair is programmed. It covers `is` and `is not` only. This is not autonomous learning. Source independence remains unresolved.
