# Maslow v0.10.239 — Phase 2 transaction

**Status:** ran on the training machine. That log is the record. The step was restored. Nothing was written. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both held.

The phase 1 copies were the start. Seed 211 digest `ef57c5e6dc177be9e8da73c58d5f97ee63b1e89b35d8ba29cfc823ebff6f11b9`. Seed 223 digest `97238b886df45b129175f162fdff59b5c5606d19aa2fef8d806fab2ffadb421b`.

One shared placed group. The frozen target was `okapi|puna|is|gray` on `during puna the okapi is gray` and `okapi is gray at puna`. Both lesson false. Gold was not an argument. Magnitude `0.01`. Evidence held on both seeds.

The probe `okapi is not gray at puna` was not a loss row. After the step both seeds read that sentence as `okapi|puna|is not|gray` on mean and on sum. That is the surface of the probe. The stored sentences still read `okapi|puna|is|gray`. The stored tuple was not replaced.

The check that failed was the phase 1 sentence.

| Seed | `bintur is dark at fjeld` mean | sum |
|---|---|---|
| 211 | `bintur\|fjeld\|is\|dark` held | `bintur\|fjeld\|is\|dark` -> `bintur\|fjeld\|is\|bintur` |
| 223 | `bintur\|fjeld\|is\|dark` held | `bintur\|fjeld\|is\|dark` -> `bintur\|fjeld\|\|dark` |

Broken 1 on each seed. Gained 0 on each seed. Shared gained 0. The untrained copy was not a match check because there was no shared gain. Written false.

```text
maslow.exe phase2
```
