# Maslow v0.10.227 — Evidence

**Status:** ran on the training machine. That log is the record. The phase 1 copy was written. No second loss was taken. PEAK stays seated. The locked checkpoint was not overwritten. The pick files were not overwritten. Phase 2 is not closed. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both held. Seed 211 pick digest `2c0429cd3de1d847ae644a5a50ef8dc9dea2146cf2d5bfd70f17f49fbc24ac56`. Seed 223 pick digest `6b93482b2e1af12afd7a64f81417d52479f2bbeb220fb90f4c1d7cdd46a9207d`. The reload matched the in-memory copy. The log does not print the unseated digest.

The step is `loss_sign` at 0.0025 from `quokka is not white`. That is the phase 1 copy, not a phase 2 loss.

| Seed | Before | After reload |
|---|---|---|
| 211 | `bintur\|fjeld\|is\|bintur` on the mean and the sum | `bintur\|fjeld\|is\|dark` on the mean and the sum |
| 223 | `bintur\|fjeld\|\|dark` on the mean and the sum | `bintur\|fjeld\|is\|dark` on the mean and the sum |

Broken is 0 on both seeds after the weights were left in place. No other sentence has that same mean tuple and that same sum tuple. Agree is 0. Conflict is 0. An untrained copy reads `at|at||is` or `at|||is` on the mean and `bintur|bintur||bintur` on the sum. It does not match the stored read. It was not saved.

No evidence update was taken, because the run did not show a second sentence that agrees or conflicts with the stored read.

```text
maslow.exe evidence
```
