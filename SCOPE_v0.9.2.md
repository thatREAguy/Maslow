# Maslow v0.9.2 — Convergence diagnostic

**Starts after:** v0.9.1 protocol run. v0.9.1 stays a valid protocol result. This command does not promote either compiler, enlarge the corpus, or change the parameter count.

Locked. The command is `maslow.exe converge`.

## Why this run exists

v0.9.1 selected weights by validation loss and stopped after 80 flat steps. The validation pair is two clear-day queries. It does not score assertions, negation, night, or overcast. A checkpoint from early in training can therefore win while most of the 960-step budget is never used. That does not answer whether either arm can fit the 35 training sentences.

## What it does

Same corpus, same two arms, same width, same five heads, same byte record, same learning rate `1e-3`, same batch of 8, same shuffle.

- Every seed runs exactly 960 optimizer steps. There is no early stop.
- Training exact-match is recorded on every step.
- The best training-fit snapshot is saved separately from the best validation snapshot.
- After the loop, both snapshots are loaded and every training sentence is dumped with its expected fields, predicted fields, and the fields that differ.
- Four seeds: `0x00910001` through `0x00910004`. Candle's CPU generator cannot be seeded, so each seed overwrites the parameters from a local generator. Embeddings are normal with deviation 0.02. Linear weights are Kaiming normal. Biases are uniform. The backbone draw is copied into both arms before the byte output layer and the typed heads are drawn.
- The byte exact-match is the same 10-byte greedy record as v0.9.1. The 35 sentences are decoded together; a test checks that this matches one-sentence greedy.

## Result lines

| Outcome | Meaning |
|---|---|
| `TYPED FIT` | Some typed seed reached 35/35. The architecture can fit. Checkpoint selection is the remaining question. |
| `BYTE FIT ONLY` | Some byte seed reached 35/35 and no typed seed did. Investigate the heads and the loss. |
| `NO FIT` | Neither arm reached 35/35. Investigate the backbone, the optimizer, and the pipeline. |

The command passes when the protocol holds: four seeds, exactly 960 steps, both checkpoints restored to the scores recorded on the curve, 84,800 and 69,915 parameters, a full 35-sentence dump at each checkpoint, and the sky checkpoint left untouched. It does not pass or fail on 35/35. That line is the diagnostic. Reaching it is not a promotion and is not a 99.4% result.

## Files

Writes `maslow_v092_experience.json` and `maslow_v092_<seed>_<arm>_<train|val>.safetensors`.

Does not write `maslow_v091_*`, `maslow_compiler_*`, `maslow_language.safetensors`, `maslow_experience.json`, or `maslow_structures.json`.

## Out of scope

- A larger corpus
- More parameters, another block, or a bidirectional encoder
- Early stopping
- Storing facts or reloading them in a second process
- Treating relation accuracy as evidence, because every label is `typical_color`
