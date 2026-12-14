# Maslow v0.10.224 — Term continues

**Status:** ran on the training machine. That log is the record. This command did not train. Each step was restored. Nothing was written. PEAK stays seated. The installed file was not replaced. Phase 1 is not closed. The candidate gate is unchanged. A flip is not a candidate. This is not a 99.4% result. This is not autonomous learning.

Eight scored sentences are in the lesson. They were counted. The three sources are not in the lesson. Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both held. Seed 223 at step 1600 digest `6b93482b2e1af12afd7a64f81417d52479f2bbeb220fb90f4c1d7cdd46a9207d`.

A flip here is the mean relation changing from `is not` to `is`. That is not the both-hit count from `phase1`. `phase1` reported 11 both-hit polarity breaks on this source and step. This read reports 19 mean-relation flips. The eight additional names are `quokka is not white`, `quokka is not white at carr`, `zebu is not white`, `during scaw the nard is not gray`, `snow is not green during daylight`, `daylight snow is not green`, `daylight grass is not blue`, and `quagga is not blue at karst`.

| Source | Piece | Loss | Flips | Lesson | Held out |
|---|---|---:|---:|---:|---:|
| `tenrec is pale` | full | 6.871406 | 0 | 0 | 0 |
| `tenrec is pale` | pole | 0.000000 | 0 | 0 | 0 |
| `tenrec is pale` | gate | 3.286667 | 0 | 0 | 0 |
| `numbat is gray at rinn` | full | 46.415222 | 19 | 3 | 16 |
| `numbat is gray at rinn` | pole | 0.001353 | 0 | 0 | 0 |
| `numbat is gray at rinn` | gate | 22.836515 | 19 | 3 | 16 |
| `numbat is gray at rinn` | subject | 21.430090 | 0 | 0 | 0 |
| `numbat is gray at rinn` | pair14 | 1.626114 | 0 | 0 | 0 |
| `quoll is not blue at jebel` | full | 0.739217 | 0 | 0 | 0 |
| `quoll is not blue at jebel` | pole | 0.361776 | 0 | 0 | 0 |
| `quoll is not blue at jebel` | gate | 0.240531 | 0 | 0 | 0 |

On `numbat is gray at rinn`, the other pieces flip nothing: overlap 0.271332, verb 0.000417, place 0.247522, empty 0, pair12 0.001866, pair13 0.000012, margin 0. Those pieces plus `pole`, `gate`, `subject`, and `pair14` sum to 46.415221. The full loss is 46.415222.

The polarity piece does not erase negation. On the placed affirmative its loss is 0.001353 and its step flips nothing. The gate piece flips the same 19 rows as the full step, including the same one context move, `overcast` to `sky` on `gray is the color of an overcast sky`. The three lesson flips are `thorn is not blue at noon`, `basalt is not black`, and `lichen is not yellow`. `silt is not white` is in the lesson and did not flip. The negative source flips nothing, while its polarity gradient is 15.376917. The placed affirmative polarity gradient is 0.128482. Its role 1 gradient is 132.542419.

The bare affirmative also flips nothing. Its polarity gradient is 0. Its pieces sum to 6.871406, the same as its full loss.

```text
maslow.exe term
```
