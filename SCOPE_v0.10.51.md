# Maslow v0.10.51 — Conditional induction

**Status:** measured on the training machine. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. The reader was not opened. Nothing is promoted. This is not a 99.4% result.

The search does not name the target relationship. It looks for an outcome that two or more entities already show. The condition is the other facts those entities share. A fact that does not change who is covered is dropped. A single shared fact is refused. That remains the older recurrence check. A different outcome of the same relation and context blocks the condition. A derived sentence is not stored.

## Control

`n0101` and `n0102` are hot at dawn, shut at frost, and cold at storm, and both are open at market. `n0103` and `n0104` share only part of that set and are not open at market. `n0105` has the pair and no market fact. The search keeps `hot at dawn` and `shut at frost`. It drops `cold at storm`. It predicts `n0105 is open at market` and does not store it.

`n0106` has the same pair and is shut at market. The prediction stops. Withdrawing those documents brings it back. The same bytes do not. Withdrawing one observed market fact leaves one supporting entity. The prediction stops. Restart recomputes both ledgers. Forwards were 0. No rule document was stored.

The search procedure is programmed. Two entities and two facts are a programmed minimum. This is not discovery of a new relation type. It is not autonomous learning. Source independence remains unresolved.

## Training machine

Release build finished in 1 minute 2 seconds. The lines matched the sandbox. The condition was `is hot at dawn` and `is shut at frost`, predicting `is open at market`. `cold at storm` was not kept. Singles refused were 2. The one prediction was `n0105 is open at market`, and it was not stored. The conflicting outcome stopped the prediction. Withdrawing that conflict restored it. Withdrawing one consequent left the prediction at 0. Restart recomputed both ledgers. Forwards were 0. Neural opens were 0. No rule document was stored. Parameters stayed 70,235.

This run did not include the test suite. Nothing is promoted.
