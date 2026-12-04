# Maslow v0.10.54 — Proposal separated from acceptance

**Status:** measured on the training machine. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. The reader was not opened. The v0.10.51 search is unchanged. Nothing is promoted. This is not a 99.4% result. This is not autonomous learning.

The training facts only propose. Acceptance is a separate check. A proposal is admitted only when two held-out entities already show its consequent and no held-out entity shows a different outcome in that same slot. The admitted rule is not stored. Restart recomputes it.

## What was separated

The proposal is `hot at dawn` and `shut at frost`, predicting `open at market`. A second proposal is `cold at dawn` and `open at frost`, predicting `shut at storm`. Neither is admitted by the search.

`n0521` and `n0522` show the first consequent. That proposal is admitted. `n0523 is open at storm` disagrees with the second proposal. That proposal is rejected. Withdrawing `n0521` leaves one held-out survivor. The first proposal returns to rejected, even though the training facts are unchanged.

`n0531` and `n0535` are predicted. `n0535 is not cold at storm` does not withdraw the rule. `n0533` is not predicted, because the rejected proposal was not admitted. The predictions are not stored.

## The negation that was not tabulated

`n0541 is shut at market` is a different outcome, not `is not`. The `is` / `is not` table is not used. The admitted rule is withdrawn and both predictions stop. Withdrawing those documents admits the rule again. `n0541` is then predicted as well. The same bytes do not return.

Restart loads the training ledger, proposes again, and only then reads the later files. Forwards were 0. No rule document was stored. Parameters stayed 70,235.

The acceptance count of two is programmed. A different outcome is a programmed conflict. This split does not discover the acceptance rule. Source independence remains unresolved.

## Training machine

Release build finished in 56.92 seconds. The lines matched the sandbox. Two proposals were made. One was admitted. One was rejected. The admitted rule was `is hot at dawn` and `is shut at frost`, predicting `is open at market`. The predictions were `n0531 is open at market` and `n0535 is open at market`. They were not stored. `n0535 is not cold at storm` did not withdraw the rule. `n0541 is shut at market` did. Admitted went to 0 and predictions went to 0. Withdrawing that fact admitted the rule again and also predicted `n0541 is open at market`. Withdrawing one acceptance entity rejected the proposal again. Restart recomputed both ledgers. Before the negation, admitted was 1 and predicted was 2. After it, admitted was 0 and predicted was 0. Forwards were 0. No rule document was stored. Parameters stayed 70,235.

The first build warned that `split` also named the older v0.10.31 ladder command. That older command was not what ran. It is now `ladder-split`. This run did not include the test suite. Nothing is promoted.
