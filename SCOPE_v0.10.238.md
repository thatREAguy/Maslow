# Maslow v0.10.238 — Beside

**Status:** ran on the training machine. That log is the record. Every step was restored. Nothing was written. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both held.

The loss was `loss_sign` on each source's own read. Gold was a score. Gold did not select an update. Magnitude `0.01`.

The role gradients are not the same direction.

| Source | Seed 211 | Seed 223 |
|---|---|---|
| `mink is pale at auk` | context `16.271072`. others near `0`. cosine with the other two near `0` | entity `3.340440`. others near `0` |
| `okapi is gray` | entity `2.116861` | entity `2.553193` |
| `okapi is gray at puna` | entity `2.118550`. copula `3.556301` | entity `16.039921`. outcome `10.629210` |

Seed 211 cosine of `mink is pale at auk` with `okapi is gray` is `-0.001361`. With `okapi is gray at puna` it is `0.000014`. The joint gradient on seed 211 drops context from `16.271072` to `0.101247`.

A single `mink is pale at auk` step on seed 211 moves context on `tenrec is pale at sike`, `numbat is gray at rinn`, and `tahr is gray at cay`. Gold both-hit `37 -> 40`. That count is a score. The joint step on seed 211 keeps `0 of 8` of those moved lines. Gold both-hit stays `37`.

A single `okapi is gray at puna` step on seed 223 moves entity on `quokka is not white` and `quokka is not white at carr`. Gold both-hit `31 -> 33`. The joint step on seed 223 keeps `5 of 6` of that source's moved lines. Gold both-hit `31 -> 33`.

Sequential order re-reads each source after the previous step. On seed 211, mink first then the other two moves `44` suite lines. Gold both-hit `37 -> 21`. `silt is not white` is in the lesson and goes `white -> silt`. `mink is pale at auk` itself goes `mink -> auk`. The shared group `okapi|puna|is|gray` is lost. Conflict reads `1`. Not repaired.

Puna first on seed 211 keeps that shared group and has conflict reads `0`. Gold both-hit `37 -> 36`.

The sealed rows `nave is pale`, `pith is not white`, and `nave is gray at unst` hold on the single steps. `pith is not blue at cloy` becomes a gold score on seed 211 only after `okapi is gray` and after puna first. Seed 223 reads `pith is not white` as `white||is not|white` before and after every arm.

Before the steps, shared groups `1`: `okapi|puna|is|gray`, members `2`. Joint still shares it. Seq mink first shares `0`. Seq puna first still shares it.

```text
maslow.exe beside
```
