# Maslow v0.10.269 — Leave the place unsaid

**Status:** ran on the training machine. That log is the record. The scores below are what `omit` printed. The seated file was not written. Its sha256 stayed `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. This command does not train the 70,235-parameter reader. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

`scene` let a tie keep the earlier action. The two actions that leave the place unsaid never won. This command keeps that choice as the starved reader, and adds a schedule that removes the mention, restores it for the same actor, then follows the less certain role. Where the actor is and whether the sentence says it are different states. Four rewrites of one sentence are not scored.

64 trials. 48 sensor readings. Noise 0.08.

| Reader | Bare requests | Place-first | Bare | During | Actor used as the bare place |
|---|---:|---:|---:|---:|---:|
| Starved class | 0.0 | 96.7% | 15.2% | 96.4% | 52.7% |
| Scheduled class | 11.0 | 91.9% | 56.7% | 91.7% | 25.5% |
| Scheduled neighbors | 11.0 | 99.8% | 100.0% | 35.9% | 0.0% |
| Shuffled class | 10.6 | 31.3% | 31.0% | 30.9% | 59.6% |

Exchanging the names: the class reader scores place-first 0.0% and during 0.0%. The neighbor reader scores place-first 99.7% and during 35.3%. The neighbor reader is using the word beside the name. `during` was not that neighbor in training, so that score stays separate. Nothing was written.

```text
maslow.exe omit
```
