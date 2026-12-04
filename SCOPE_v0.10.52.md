# Maslow v0.10.52 — Blind generalization

**Status:** implemented. The training machine has not pasted this run. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. The reader is not opened. The v0.10.51 search is unchanged. Nothing is promoted. This is not a 99.4% result.

Discovery sees only the training facts. Evaluation entities are admitted afterward. The frozen rules are applied to them. They are not fed back into the search.

## Measurement

Two rules are found. `hot at dawn` and `shut at frost` predict `open at market`. `cold at dawn` and `open at frost` predict `shut at storm`. `cold at storm`, `hot at storm`, and `hot at market` are not kept. Four single-fact groups are refused. Training predictions are 0.

On the unseen entities there are 2 correct predictions, 2 incorrect predictions, and 5 refusals. The incorrect pair is `n0306 is open at market` and `n0310 is shut at storm`. Both entities carry an explicit `is not` of that outcome. The frozen search does not treat `is not` as a different outcome of `is`. A different outcome in the same relation and context is refused. A partial pair is refused. An irrelevant fact is refused.

Withdrawing one training consequent removes only that rule. The other rule remains, including its incorrect `is not` prediction. Restart recomputes both ledgers before the evaluation files are admitted. Forwards were 0. No rule document was stored. Predictions were not stored.

The search procedure is programmed. This run does not teach the mechanism to read `is not`. It is not autonomous learning. Source independence remains unresolved.
