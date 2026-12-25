# Maslow v0.10.270 — A span, not an offset

**Status:** ran on the training machine. That log is the record. The scores below are what `span` printed. The seated file was not written. Its sha256 stayed `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. The build warned that `Ask::Both` is never constructed. The run does not use it. This command does not train the 70,235-parameter reader. PEAK stays seated. Phase 2 is not closed. Phase 3 has not started. This is not a 99.4% result. This is not autonomous learning.

`omit` missed `during` because that word was not a trained neighbor. A wider fixed window can learn `during` and still break when `the` moves the actor. This command trains on `at` and `during`, at the front and at the end. One sentence is one sensor reading. `the` is not in the training sentences. Name vectors stay frozen.

64 trials. 48 sensor readings. 160 sentences in each test.

| Reader | At | Bare | During front | During end | During, then `the` | Actor | Place | Empty | Swap `the` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Window of four | 89.6% | 89.6% | 90.7% | 90.6% | 78.7% | 98.4% | 80.1% | 17.2% | 76.2% |
| Attention on each side | 92.7% | 59.3% | 94.9% | 90.3% | 95.3% | 100.0% | 95.3% | 4.7% | 95.2% |

The window's loss on `the` is the place, not the actor. Attention holds that sentence and the swapped names. It is worse when the sentence names no place. Neither score is a suite gain. Nothing was written.

```text
maslow.exe span
```
