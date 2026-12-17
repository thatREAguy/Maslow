# Maslow v0.10.237 — Both

**Status:** ran on the training machine. That log is the record. The sweep was restored. Nothing was written. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both held.

Seeds 211 and 223. Magnitude `0.01`. The loss was `loss_sign` on each seed's own read. Gold was not an argument. 22 sources. 8 lesson rows skipped. 10 watched controls skipped. 30 sentences were not the same complete read.

`clean true` in this log means the source read held and neither seed broke a previous both-hit. It does not mean a new both-hit was shared. Shared gained was 0 on all 22 sources. `both candidate false.`

| Source | Seed 211 | Seed 223 |
|---|---|---|
| `mink is pale at auk` | gained `numbat is gray at rinn`, `tahr is gray at cay`, `tenrec is pale at sike`. broken 0 | gained 0. broken 0 |
| `okapi is gray at puna` | gained 0. broken 0 | gained `quokka is not white`, `quokka is not white at carr`. broken 0 |
| `okapi is gray` | gained `numbat is gray at rinn`. broken 0 | gained 0. broken 0 |
| `coypu is pale` | gained `bintur is dark at fjeld`, `numbat is gray at rinn`. broken 1 | gained 0. broken 0 |
| `cuscus is not green at kame` | gained 0. broken 8 | gained `civet is not green at kavir`. broken 1 |

`quagga is not blue at karst` was a shared source. Both seeds read it as `quagga|quagga|is not|blue`. That read is grounded and it is not the gold tuple. The step was restored. It gained nothing on both seeds.

No sentence became a new both-hit on both seeds. Tests 2 and 3 did not occur together. The untrained copy was not stepped. Nothing was written.

```text
maslow.exe both
```
