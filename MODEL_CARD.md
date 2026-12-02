# Maslow model card

Status: **weights are not yet released.** Language training is in progress. When published, the weights will be licensed under Apache-2.0, the same license as the code. They are trained from scratch in this repository and are not derived from a pretrained model.

This card describes the models implemented in the source. It does not report unpublished training scores.

## Model details

- **Name:** Maslow
- **Author:** Elijah Godsil
- **Type:** research prototype
- **Framework:** Rust, [Hugging Face Candle](https://github.com/huggingface/candle) (`candle-core`, `candle-nn`)
- **Current research tip:** v0.10.22 scale harness. The v0.10.1 deployment targets are not achieved.
- **Leading reader:** v0.9.4.7 (`maslow local`), pointer weight 0.50. No later candidate has been promoted.

Two networks appear in the locked tests:

| Model | Role | Architecture | Parameters (locked in tests) |
|---|---|---|---|
| Byte-level `TinyTransformer` | Early language specialist | Decoder-style block: token and position embeddings, one multi-head attention block, feed-forward network, language-model head | 84,800 |
| Typed compiler | Semantic compiler / leading reader backbone | Same block width, plus typed heads; v0.9.4.2 and later add five 64-dimensional role vectors | 69,915 typed; 70,235 with role vectors |

The language specialist is constructed as `TinyTransformer::new(64, 256, 32, 4, device)`: width 64, byte vocabulary 256, maximum sequence length 32, 4 heads. Layer-norm tensors are created as constants and are not part of the 84,800-parameter varmap count (see `SCOPE_v0.9.1.md`).

The implemented networks use FP32. Quantization is a possible future optimization, not a current property of the model. Weights are initialized in-process (random normal, mean 0, standard deviation 0.02) and trained in this repository. Checkpoints are written as `.safetensors` files at runtime and are not committed.

## Training data

The training and evaluation corpora are written for Maslow. The reader corpus is a small, closed set of color and sky sentences. v0.10.8 checks a second closed set of 3,705 canonical sentences. A fact is an entity, a context, a relation, and an outcome. A conflict is reported inside its own context. An eligible attribute is not discarded with a contradicted compound. Neither set is scraped web text.

## Intended use

Research use only: study of a budget-aware gate, on-demand specialists, seeded grammar versus neural proposals, and fact verification on this closed corpus. `maslow verify` reads a retained-fact ledger and does not load weights. `maslow recall` answers a recognized query from the grammar and the ledger without loading weights. Unrecognized wording can activate the neural reader (the v0.9.4.7 local checkpoint, when present). That reading is an unverified proposal: it cannot answer and it is not stored. `maslow reconstruct` fills a consistent ledger record back into the grammar slot and does not load weights.

## Limitations

- This is not a product and not a general language model.
- It does not answer open-domain questions.
- A retained color is not treated as a verified fact. Mixed evidence can mark a record `contradicted`; a query then misses rather than answering.
- 99.4% was recorded in the scope files as a research target, not as a measured result. Do not treat any score in those files as a product claim.
- The planning specialist and the Lawyer brain are stubs. v0.10.22 attempts one hundred facts: five labeled sentences through the locked 70,235-parameter reader and ninety-five written straight into the ledger. A verified neural fact can be said, contradicted, and corrected. A torn save keeps the latest generation instead of reviving a rejected claim. Ledger size, peak memory, and query time are measured and not optimized. The trained v0.9.4.7 file is not replaced.
- Weights are not published yet.
- The foundation command's peak of 70,235 parameters is a budget reservation, not a loaded model.
- v0.10.22 separates reader facts from ledger facts at a scale of one hundred and keeps a contradicted fact contradicted after a torn save. It does not establish that the loaded checkpoint is a better reader than v0.9.4.7. That comparison has not been measured, so no candidate is promoted.

## Evaluation

Evaluation is the locked protocol in `cargo test` and the corresponding `SCOPE_v*.md` file. A command passes when that protocol holds. v0.10.22 passes when ninety-five ledger facts keep their standing across a restart, a verified neural fact is said, an unverified one is not, and a torn file does not revive a contradicted fact. A neural match count is reported and is not a promotion. This card does not invent accuracy metrics.

## License

Code, documentation, and future released weights: [Apache License 2.0](LICENSE).
