# Maslow v0.10.268 — Learn from a scene change

**Status:** ran on the training machine. That log is the record. The scores below are what `scene` printed. The seated file was not written. Its sha256 stayed `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. This command does not train the 70,235-parameter reader. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

`prefer` kept the old place above the entity and made seed 211's context step infeasible. This command does not continue that update. It is a separate two-head learner.

The actor and the setting are different heads. A requested scene change supplies two noisy bits. Four text views can be combined before one update. The test is text only. The test names are new. Relation and outcome are not scored. A suite gain is not this score.

64 trials. 48 sensor readings. Noise 0.08. 160 place-first, 160 bare, and 160 unseen during sentences.

| Condition | Place-first | Bare | During | Entity copied, place-first | Entity copied, bare |
|---|---:|---:|---:|---:|---:|
| Before | 10.1% | 17.6% | 6.1% | 23.5% | 30.2% |
| Random signals | 71.5% | 82.7% | 65.1% | 0.4% | 6.0% |
| Shuffled sensors | 2.8% | 26.1% | 2.0% | 23.9% | 27.2% |
| Choose the scene | 95.0% | 27.2% | 85.3% | 2.1% | 35.3% |
| Choose, then four views | 92.6% | 46.0% | 82.4% | 2.2% | 28.2% |

Choosing the scene raised the place-first score and the unseen during score. It lowered the bare score. Grouping four views raised the bare score and lowered the during score. Those two scores stay separate. Shuffled sensors do not learn the pair. Nothing was written.

```text
maslow.exe scene
```
