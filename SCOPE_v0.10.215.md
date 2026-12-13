# Maslow v0.10.215 — Seeds

**Status:** ran on the training machine. That log is the record. This command did not train. Each step was restored. No checkpoint was written. The seated file was not rewritten. The locked checkpoint was not overwritten. The pick files were not rewritten. No copy is installed. This is not a 99.4% result. This is not autonomous learning.

Seed 199 at step 3200, seed 211 at step 2000, and seed 223 at step 1600. Each file has 124,381 parameters. Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both held. The in-memory slot on `tenrec is pale` returned to 1.000000, 0.002845, and 0.997621. A hit is both tuples. The steps are not a training setting.

Before any step, seed 199 already matches both tuples on `tenrec is pale`, `quokka is not white`, `qivex is blue at zorp`, and `qivex is not blue`. Seed 223 already matches both on `tenrec is pale` and `quoll is not blue at jebel`. Those are not produced by this step.

A new direct hit at 0.005:

| Source | 199 | 211 | 223 |
|---|---|---|---|
| `tenrec is pale` | already both | 0 → 1 | already both |
| `numbat is gray at rinn` | 0 → 1 | 0 → 1 | 0 → 1 |
| `quokka is not white` | already both | 0 → 1 | 0 → 1 |
| `quoll is not blue at jebel` | 0 → 1 | 0 → 1 | already both |

The placed affirmative is the only direct correction that is new on all three seeds. At 0.0005 the only new direct hit is seed 211 on `numbat is gray at rinn`. The other direct rows do not become both hits at 0.0005.

Transfer is not the same on two seeds. On seed 211, supervising `quokka is not white` at 0.005 makes all three other rows both hits: `tenrec||is|pale`, `numbat|rinn|is|gray`, and `quoll|jebel|is not|blue`. Seed 223 does not do that. Its bare-negative step at 0.005 makes both unfamiliar rows both hits, `qivex|zorp|is|blue` and `qivex||is not|blue`, and it leaves `numbat` as `gray|rinn|is|gray`. Seed 199 does not gain an other-row hit. Its placed-negative step does move `cuscus is not green at kame` from `cuscus||is not|green` to `cuscus|kame|is not|green` on both reads. The summary counts that as kept, so the gain is not in `other both`.

The polarity wipe is one arm. Seed 223, supervising `numbat is gray at rinn` at 0.005, turns four `is not` relations into `is`: `quokka`, `quoll`, `qivex is not blue`, and `cuscus is not green at kame`. `polarity lost 4`. `kept broken 1`. `other both` falls from 2 to 1. No other arm loses a gold relation.

On seed 211 the bare affirmative step at 0.005 is a direct hit and not a transfer. `quokka` and `quoll` land on the word `not`. `fern is green at noon` becomes `fern|is|is|green`. `cuscus` lands on `not`. `qivex is not blue` was already both and becomes `qivex|not|is not|blue`. The relation word stays `is not`. The context word moves. `kept broken 2`. `unfamiliar both` falls from 1 to 0.

A gold-free update was not run. A contrastive arm was not run. A protocol PASS is not a score.

```text
maslow.exe seeds
```
