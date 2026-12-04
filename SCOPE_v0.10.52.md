# Maslow v0.10.52 — Blind generalization

**Status:** measured on the training machine. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. The reader was not opened. The v0.10.51 search is unchanged. Nothing is promoted. This is not a 99.4% result.

Discovery sees only the training facts. Evaluation entities are admitted afterward. The frozen rules are applied to them. They are not fed back into the search.

## Measurement

Two rules are found. `hot at dawn` and `shut at frost` predict `open at market`. `cold at dawn` and `open at frost` predict `shut at storm`. `cold at storm`, `hot at storm`, and `hot at market` are not kept. Four single-fact groups are refused. Training predictions are 0.

On the unseen entities there are 2 correct predictions, 2 incorrect predictions, and 5 refusals. The incorrect pair is `n0306 is open at market` and `n0310 is shut at storm`. Both entities carry an explicit `is not` of that outcome. The frozen search does not treat `is not` as a different outcome of `is`. A different outcome in the same relation and context is refused. A partial pair is refused. An irrelevant fact is refused.

Withdrawing one training consequent removes only that rule. The other rule remains, including its incorrect `is not` prediction. Restart recomputes both ledgers before the evaluation files are admitted. Forwards were 0. No rule document was stored. Predictions were not stored.

The search procedure is programmed. This run does not teach the mechanism to read `is not`. It is not autonomous learning. Source independence remains unresolved.

## Training machine

Release build finished in 47.51 seconds. The lines matched the sandbox. Discovery finished before the evaluation files were admitted. The two rules were `is hot at dawn` with `is shut at frost` predicting `is open at market`, and `is cold at dawn` with `is open at frost` predicting `is shut at storm`. Singles refused were 4. Training predictions were 0.

The unseen predictions were `n0301 is open at market`, `n0302 is shut at storm`, `n0306 is open at market`, and `n0310 is shut at storm`. That is 2 correct, 2 incorrect, and 5 refusals. The incorrect pair already says `is not` of the predicted outcome. Withdrawing one consequent left only the storm rule, including `n0310`. Restart recomputed both ledgers. Before withdrawal the prediction count was 4. After it the count was 2. Forwards were 0. Neural opens were 0. No rule document was stored. Predictions were not stored. Parameters stayed 70,235.

This run did not include the test suite. Nothing is promoted.
