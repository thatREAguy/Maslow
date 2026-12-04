# Maslow v0.10.55 — One path

**Status:** measured on the training machine. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. The reader was not opened. Nothing is promoted. This is not a 99.4% result. This is not autonomous learning.

Discovery, contradiction screening, and held-out acceptance run in one function. The same function rebuilds the rule status from the saved ledgers. Reload does not read the evidence files. `condition`, `blind`, `oppose`, `split`, and the older `unify` command are unchanged.

The command is `govern`. It is not named `unify` or `split`. Those names already belong to older commands. The v0.10.31 ladder command remains `ladder-split`.

## What one pass did

Screening removes a fact when the same entity, context, and outcome are also stored as `is not`, or the reverse. The unscreened proposal included `cold at dawn` and `open at frost`, predicting `shut at storm`. `n0608 is not cold at dawn` removes that premise, so the screened proposal does not. Two proposals remain.

`hot at dawn` and `shut at frost`, predicting `open at market`, has two held-out entities that already show the consequent. It is admitted. `cold at storm` and `hot at frost`, predicting `open at dawn`, meets `n0661 is not open at dawn`. It is rejected. Withdrawing one held-out consequent rejects the first proposal as well.

`n0631` is predicted. `n0636 is not hot at dawn` is a contradicted premise, so it is not predicted. `n0637` is not predicted, because the rejected proposal was not admitted. The prediction is not stored.

`n0641 is shut at market` and `n0642 is not open at market` withdraw the admitted rule. Predictions drop to 0. Withdrawing those documents admits the rule again. `n0641` and `n0642` are then predicted as well.

Restart loads only the ledgers. The evidence directories are already gone. Admitted was 1 and predicted was 1. After the negation, admitted was 0. After those documents were withdrawn, predicted was 3. The one-witness ledger admitted 0. Forwards were 0. No rule document was stored. Parameters stayed 70,235.

The screen, the count of two, and the conflict test are programmed. This path does not discover them. Source independence remains unresolved.

## Training machine

Release build finished in 53.81 seconds, with no command-name warning. The lines matched the sandbox.

The unscreened proposal contained three rules, including `cold at dawn` and `open at frost` predicting `shut at storm`. Screening dropped that rule. Two remained. One was admitted and one was rejected. The prediction was `n0631 is open at market`. It was not stored. The negation withdrew the rule: admitted 0 and predictions 0. Withdrawing those documents admitted the rule again and predicted `n0631`, `n0641`, and `n0642`. Withdrawing one acceptance entity rejected the proposal again.

Restart used the ledgers after the evidence files were gone. Admitted was 1 and predicted was 1. After the negation, admitted was 0 and predicted was 0. Restored predicted was 3. The one-witness ledger admitted 0. Forwards were 0. No rule document was stored. Parameters stayed 70,235. This run did not include the test suite. Nothing is promoted.
