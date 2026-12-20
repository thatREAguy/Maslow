# Maslow v0.10.244 — Spare acquisition

**Status:** locked. Not yet run. This file is not a training-machine log. Nothing was written by this lock. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both are checked and not replaced.

## What v0.10.243 already showed

`correct` admitted one gap, `the saiga is dark at ridge`, from the shared read `saiga|ridge|is|dark`. Civet was already read and was not the loss. Kudu was not corroborated. The anchor was not a loss row. The probe was not a loss row. Gold was not an argument.

The active-set projection then held 139 of 144 margins on seed 211 and 131 of 144 on seed 223. The keep test was every margin. Both steps were discarded. Applied false. Broken 0. Gained 0. Nothing was written. The empty feasible set was the refusal, not solver time. Those two counts are the projection's counts. They are not a result of this command.

Nine tenths of 144 is 129.6, so 130 held margins would have passed the keep test below. That does not say the hinge step will hold 139 or 131. This step is not that projection.

## What changed

`loss_sign` stays the evidence term. No parameter is added. Magnitude stays `0.01`. Gold is still only a score.

A margin at or above zero adds nothing. A negative margin adds `relu(-margin)`. The hinge gradients are averaged by the margin count, so one open margin does not swamp the evidence gradient. A margin that was still negative after the previous kept round is weighted twice. That extra weight clears when the margin holds.

The floor is zero, not one. The half-space already in the reader is `margin >= 0`. Span masses sit near `[0, 1]`. Asking the chosen span to beat its competitor by 1 would be a constraint those scores do not have room for.

A round is kept when `held * 10 >= count * 9`. A round that fails that test is restored, and the loop stops. At most three rounds. The hard projection is not called.

The diagnostic call restores the phase 1 copies. A file is written only when the existing phase 2 closer passes: a shared new both-hit on both seeds and both poolings, no regression, carried and anchor and retained rows held, no contradiction overwrite, and the untrained copy does not match that both-hit. Nine tenths is not that closer. The write path, if it is reached, is `maslow_v01244_unseated`. The phase 1 copies are not overwritten. The copy is not installed.

## Not claimed

This command has not run. Do not read a kept round as phase 2 closed. Do not read a refused round as a seated reader.

```text
maslow.exe spare
```
