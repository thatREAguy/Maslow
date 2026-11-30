# Maslow v0.9 — Semantic compiler

**Starts after:** v0.8.1 measurement corrections, verified on `main` at `c1a4f8d`. v0.8 remains on branch `v0.8` at `aec89a8`.

This scope is not a result. Nothing in it is implemented until it is locked. It does not claim a 99.4% reduction.

The change is the training objective. The language specialist is not given more steps on `sky_corpus_v1`. A likely next byte is not a verified fact.

## What the current trainer actually does

`TinyTransformer::new(64, 256, 32, 4)` is one block, byte vocabulary 256, maximum sequence 32. The live varmap is 84,800 parameters. `train_with_strategy` walks overlapping windows of one concatenated string, one sequence at a time, and optimizes next-byte cross-entropy. On a learning-rate change it constructs a new AdamW and drops the moments. `save` and `resume` belong to that next-byte cycle and to `maslow_language.safetensors`. v0.9 does not call them and does not replace that file.

## Three stores

| Knowledge | Example | Where it lives | Counts as learned |
|---|---|---|---|
| How to read an unfamiliar sentence | "What color is the daytime sky?" compiles to a query | Neural weights, only while that reading is uncertain | Yes, the weights |
| A verified relationship | sky, typical color, clear day, blue | Structural memory, with the context in the key | Yes, the fact |
| A new explanation | "Why does the sky appear blue?" | No store in this version | No |

The IR schema and the parser that reads a well-formed IR string are seeded. They do not count as learned. There is no seeded parser for natural language. A familiar fact, once acquired, is resolved by the structural core. The neural specialist is loaded only to read language that the core cannot already resolve.

## Intermediate representation

Every compiled value is one of:

- `ASSERT(entity, relation, value, context)`
- `QUERY(entity, relation, context)`
- `NEGATE(entity, relation, value, context)`

Context is required. It is part of the key. These are different facts:

- sky, typical color, clear day → blue
- sky, typical color, night → dark
- sky, typical color, overcast → gray
- sky, typical color, sunset → orange

The clear-day fact must not answer a night, overcast, or sunset question. A sentence that does not support a context does not default to clear day. `The sky is ____` is refused, not completed with "blue". Equivalent questions that do support the same context compile to the same typed value. Wording is not stored as the knowledge.

Serialization is the fixed 10-byte record in the next section, not the readable sentence above. A string that does not parse as one record is refused. It is not repaired into the nearest fact. Reports expand a record to the readable form, for example `Qskyday---` prints as `QUERY(sky, typical_color, clear_day)`.

## Byte serialization

`TinyTransformer::new(64, 256, 32, 4)` keeps positional embeddings of length 32 inside the 84,800 parameters. The sequence length cannot be raised without changing that count. `QUERY(sky, typical_color, clear_day)` does not fit in a 32-byte window beside a sentence, so the model is trained on this record:

| Field | Bytes | Codes |
|---|---|---|
| Operation | 1 | `A` assert, `Q` query, `N` negate |
| Entity | 3 | `sky` `gra` `sno` `coa` `sun` |
| Context | 3 | `day` clear day, `nit` night, `ovr` overcast, `set` sunset |
| Value | 3 | `blu` `grn` `wht` `blk` `yel` `gry` `org` `drk`, or `---` on a query |

The relation is `typical_color` for every example in this corpus, and the expanded form always prints it. Training sentences are at most 21 bytes, so `sentence + newline + record` is at most 32. `daytime`, `coal`, `sunset`, `why`, and `____` do not appear in training text. Early-stop loss uses two validation paraphrases that are not the four generalization probes.

## What a compiled value may do

| Emitted IR | Runtime rule |
|---|---|
| `QUERY` for an acquired fact | Reconstruct from structural memory. Do not call the neural model again for that lookup. |
| `QUERY` with no acquired fact | Refuse. Do not guess a value. |
| `ASSERT` at runtime | Score the parse. Do not write a fact. Runtime generation is not evidence. |
| `NEGATE` | Score the parse. Do not write the positive fact, and do not delete an acquired fact. |
| Unparsed or missing context | Refuse. |
| A why-question | Refuse. There is no reasoning specialist in this version. |

Facts are acquired only from training statements whose target IR parses and matches the seeded answer key. The key is the authority, like the arithmetic executor. It is not learned. A training statement that disagrees with the key is stored once as a failure and is not acquired. An unseen entity stays unknown even if the key contains its answer: the key must not leak into memory through a lucky runtime guess.

## Corpus

Corpus id: `compiler_corpus_v1`. The text is written for Maslow. No external pretrained weights, no scraped pages, and no copyrighted corpus. It is not a handful of repeated sentences, and it is not `sky_corpus_v1`.

The seeded key is exactly:

| Entity | Relation | Context | Value |
|---|---|---|---|
| sky | typical_color | clear_day | blue |
| sky | typical_color | night | dark |
| sky | typical_color | overcast | gray |
| sky | typical_color | sunset | orange |
| grass | typical_color | clear_day | green |
| snow | typical_color | clear_day | white |
| coal | typical_color | clear_day | black |
| sun | typical_color | clear_day | yellow |

Training covers assertions, questions, negations, and paraphrases for every row except coal and except sky at sunset. Coal is the unseen entity. Sunset is the unseen context. Several paraphrases of sky at clear day, and of grass, are held out of the training text entirely. No held-out sentence may be a substring of a training sentence. Negation examples include "snow is not green" and must target `NEGATE`, not `ASSERT`.

## Four arms, one architecture

Each arm starts from its own freshly initialized weights. Same constructor: `TinyTransformer::new(64, 256, 32, 4)`. The run fails if any arm is not 84,800 parameters. Same cap: 960 optimizer steps. Same learning rate: constant `1e-3`. No Reduce, Increase, or Hybrid switch inside the run. The existing refusal of Constant on `sky_corpus_v1` stays in force because this is a different corpus and a different command.

| Arm | Objective | Loop |
|---|---|---|
| A — Baseline | Next byte of the training sentences | Current loop: overlapping windows, one sequence, taken in order |
| B — Optimized | Next byte of the same sentences | Windows built once, exact-duplicate windows dropped, shuffled, batches of 8 |
| C — Compiler | Next byte of the serialized IR target | Same optimized loop, on language-to-IR pairs |
| D — Hybrid | Alternating steps of B and C | Same optimized loop, one next-byte step then one IR step |

A against B measures the loop. C against B measures the objective. D reports whether the extra next-byte steps help or hurt the same structural suite. If held-out loss does not improve for 80 consecutive steps, that arm stops. Remaining steps are reported and are not spent. Stopping is not a strategy change. The loss used for that decision is not the exact-match score printed at the end.

Optimizer moments are kept if a later version changes the learning rate. v0.9 does not change it, so no arm rebuilds AdamW.

## Evaluation

Every arm is scored on the same held-out suite. Next-byte accuracy is reported for A and B and is not structural success.

| Probe | Correct outcome |
|---|---|
| Held-out paraphrase of an acquired fact | Exact typed `QUERY` |
| Second request for that fact, new process, loaded structure file | Lookup or reconstruction, neural parameters 0, gate credits 0 |
| Coal, any context | Refuse. No stored color. |
| Sky at sunset | Refuse. The clear-day fact must not supply orange or blue. |
| Sky at night after the night fact was acquired | `dark`, not `blue` |
| `The sky is ____` | Refuse |
| `Snow is not green` | Typed `NEGATE`. Snow's color is still white if that fact was acquired. |
| `Why does the sky appear blue?` | Refuse |
| IR that does not parse | Refuse, and do not count it as a fact |

Also report, per arm: steps actually run, elapsed time, steps per second, peak process RSS, structural exact-match count, false stores, requests resolved with neural parameters at 0, and gate credits spent while compiling. Peak RSS is the process working set (`GetProcessMemoryInfo` on Windows, resident pages on Linux), not a device-allocator statistic. Training is CPU.

## Command

`maslow.exe compiler`

Writes only:

- `maslow_compiler_A.safetensors`
- `maslow_compiler_B.safetensors`
- `maslow_compiler_C.safetensors`
- `maslow_compiler_D.safetensors`
- `maslow_compiler_experience.json`
- `maslow_compiler_structures.json`

Does not read or write `maslow_language.safetensors`, `maslow_experience.json`, or `maslow_structures.json`. If `maslow_language.safetensors` is already present, its length is checked before and after and must be unchanged.

The command passes when the protocol holds: four arms at 84,800 parameters, none over 960 steps, held-out text disjoint from training, context-free and why-questions refused, coal and sunset not stored, negation not stored as an assertion, a reloaded acquired fact answered with neural parameters 0, and the old language checkpoint untouched. It does not pass or fail on whether C beats B. That comparison is printed as a hypothesis result. Either outcome is a valid record. A worse compiler is not promoted over the existing language checkpoint.

## Out of scope

- More steps, a larger width, more layers, or a larger vocabulary
- A subword tokenizer trained from the corpus (it would change the embedding and output layer, so it is not this comparison)
- A seeded grammar or classifier race against the transformer
- External pretrained weights
- A physics or explanation specialist for "why"
- Runtime `ASSERT` creating new facts
- Composition of arithmetic structures from v0.8
- Any use of `save` or `resume`
- Any claim that a lower next-byte loss, or a smaller structure file, is a 99.4% result
