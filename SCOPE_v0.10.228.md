# Maslow v0.10.228 — Origin

**Status:** ran on the training machine. That log is the record. This command did not train. Nothing was written. PEAK stays seated. Phase 2 is not closed. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both held.

| Seed | Unseated file | Unseated digest | Pick digest |
|---|---|---|---|
| 211 | `13b9ac6a91332e5060642cd78042ac2f7b45733049f6753c66ce46c1b7c1a9f9` | `ef57c5e6dc177be9e8da73c58d5f97ee63b1e89b35d8ba29cfc823ebff6f11b9` | `2c0429cd3de1d847ae644a5a50ef8dc9dea2146cf2d5bfd70f17f49fbc24ac56` |
| 223 | `54628452a37ad6445daf2fc280aaa18b1d252341411a8b686e82b1b1be5999fd` | `97238b886df45b129175f162fdff59b5c5606d19aa2fef8d806fab2ffadb421b` | `6b93482b2e1af12afd7a64f81417d52479f2bbeb220fb90f4c1d7cdd46a9207d` |

The file hash is the same after the reload. The pick digests match the earlier logs.

The stored read is `bintur|fjeld|is|dark` on both reads, on both seeds. Before the gold step, seed 211 read `bintur|fjeld|is|bintur` and seed 223 read `bintur|fjeld||dark`. The provenance is the gold step of 0.0025 on `quokka is not white`. The repeated evidence sentence is excluded. Preexisting is 0. Produced is 0. Suite conflicts are 0. Corroborated is false. The stored read is not independent evidence.

| Seed | Probe | Both reads | Conflict | Written |
|---|---|---|---|---|
| 211 | `bintur is pale at fjeld` | `bintur\|fjeld\|is\|pale` | true | false |
| 211 | `bintur is not dark at fjeld` | `bintur\|bintur\|is not\|dark` | false | false |
| 223 | `bintur is pale at fjeld` | `bintur\|fjeld\|\|pale` | true | false |
| 223 | `bintur is not dark at fjeld` | `bintur\|fjeld\|is not\|dark` | true | false |

Seed 211 does not call the second probe a conflict because the context is `bintur`, not `fjeld`. The file was not written in any case. That is the absence of a write, not a learned refusal.

The untrained mean does not match the `evidence` log. Seed 211 now reads `is|||dark` and earlier read `at|at||is`. Seed 223 now reads `bintur|bintur||bintur` and earlier read `at|||is`. The sum is `bintur|bintur||bintur` in both logs. Neither run matches the stored tuple. The control is not stable, and the cause was not tested.

Both-hits are 39 of 70 on seed 211 and 34 of 70 on seed 223. That count is a score. Subsequent learning is false.

```text
maslow.exe origin
```
