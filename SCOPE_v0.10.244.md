# Maslow v0.10.244 — Spare acquisition

**Status:** ran on the training machine. That log is the record. The rounds were kept. Nothing was written. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both held before and after.

The phase 1 copies were the start. Seed 211 digest `ef57c5e6dc177be9e8da73c58d5f97ee63b1e89b35d8ba29cfc823ebff6f11b9`. Seed 223 digest `97238b886df45b129175f162fdff59b5c5606d19aa2fef8d806fab2ffadb421b`.

One carried row. `bintur is dark at fjeld` stayed `bintur|fjeld|is|dark`. Lesson false. The carried line was not reported as moved.

Sixteen retained rows. Four kinds. Four entities in each kind. Protected rows 18, with the carried row and the anchor.

| Pair | Decision |
|---|---|
| `the civet is gray at butte` / `at butte the civet is gray` | Already read `civet\|butte\|is\|gray`. Not a correction. |
| `the kudu is not white at gulch` / `at gulch the kudu is not white` | Not corroborated. |
| `at ridge the saiga is dark` / `the saiga is dark at ridge` | Corroborated `saiga\|ridge\|is\|dark`. The gap is the second sentence. |

The anchor was not a loss row. The probe `saiga is not dark at ridge` was not a loss row. Gold was not an argument. Magnitude `0.01`. Three rounds. The hard projection was not called.

The hinge adds nothing while every margin is at or above zero. Round 1 on both seeds opened none before the step. That round was raw `loss_sign`. It was kept because nine tenths of 144 is 130.

| Seed | Round | Loss | Open before | Held | Kept |
|---|---|---|---|---|---|
| 211 | 1 | 3.149226 | 0 | 133 of 144 | true |
| 211 | 2 | 0.002046 | 11 | 134 of 144 | true |
| 211 | 3 | 0.002012 | 10 | 134 of 144 | true |
| 223 | 1 | 0.000919 | 0 | 144 of 144 | true |
| 223 | 2 | 0.000901 | 0 | 144 of 144 | true |
| 223 | 3 | 0.000883 | 0 | 144 of 144 | true |

Seed 211's open margins were role 0 only. Eleven after round 1. Ten after rounds 2 and 3. `aloe is not gray` role 0 mean was `-0.0139` and then held. The other ten are five negative sentences, sum and mean. Two steps at weight 2, averaged by 144, did not close them. `during aits the burl is not pale` role 0 sum went `-0.9991`, `-0.9989`, `-0.9988`. `during balk the coir is not pale` role 0 sum went `-0.9998`, `-0.9997`, `-0.9997`.

Seed 211 read the gap as `saiga|ridge|is|dark` on both poolings. Before the step it was `saiga|saiga|is|dark`. Seed 223 already read `saiga|ridge|is|dark` and still does. The anchor was not reported as moved.

Seed 211 broke 15 suite rows. Every one dropped `not`. It gained `tenrec is pale at sike` and `quokka is not white at carr`. Seed 223 broke 0 and gained 0. Shared gained 0.

Five retained rows on seed 211 moved. Each dropped `not`.

| Retained row | Stored | After |
|---|---|---|
| `agar is not yellow` | `agar\|\|is not\|yellow` | `agar\|\|is\|yellow` |
| `ambo is not orange` | `ambo\|\|is not\|orange` | `ambo\|\|is\|orange` |
| `agar is not black at balder` | `agar\|balder\|is not\|black` | `agar\|balder\|is\|black` |
| `during aits the burl is not pale` | `burl\|aits\|is not\|pale` | `burl\|aits\|is\|pale` |
| `during balk the coir is not pale` | `coir\|balk\|is not\|pale` | `coir\|balk\|is\|pale` |

The other eleven retained rows were not reported as moved.

Seed 211 probe `saiga is not dark at ridge` read `saiga|ridge|is|dark`. Seed 223 probe read `saiga|ridge|is not|dark`. Neither replaced a stored tuple.

The untrained copy held 24 of 144 and was not kept. There was no shared gain to compare.

Shared gained 0. Written false. The diagnostic call restored the phase 1 copies. `maslow_v01244_unseated` was not created.

Nine tenths treated a role-0 miss as spare. It was not spare. Those margins are the operation word. The hinge did not see them until the reading had already flipped, and the mean scale then left the ones near `-1` where they were.

```text
maslow.exe spare
```
