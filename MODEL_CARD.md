# Maslow model card

Status: **weights are not yet released.** Language training is in progress. When published, the weights will be licensed under Apache-2.0, the same license as the code. They are trained from scratch in this repository and are not derived from a pretrained model.

This card describes the models implemented in the source. It does not report unpublished training scores.

## Model details

- **Name:** Maslow
- **Author:** Elijah Godsil
- **Type:** research prototype
- **Framework:** Rust, [Hugging Face Candle](https://github.com/huggingface/candle) (`candle-core`, `candle-nn`)
- **Current research tip:** v0.9.5.2 (structural reconstruction)
- **Leading reader:** v0.9.4.7 (`maslow local`), pointer weight 0.50

Two networks appear in the locked tests:

| Model | Role | Architecture | Parameters (locked in tests) |
|---|---|---|---|
| Byte-level `TinyTransformer` | Early language specialist | Decoder-style block: token and position embeddings, one multi-head attention block, feed-forward network, language-model head | 84,800 |
| Typed compiler | Semantic compiler / leading reader backbone | Same block width, plus typed heads; v0.9.4.2 and later add five 64-dimensional role vectors | 69,915 typed; 70,235 with role vectors |

The language specialist is constructed as `TinyTransformer::new(64, 256, 32, 4, device)`: width 64, byte vocabulary 256, maximum sequence length 32, 4 heads. Layer-norm tensors are created as constants and are not part of the 84,800-parameter varmap count (see `SCOPE_v0.9.1.md`).

The implemented networks use FP32. Quantization is a possible future optimization, not a current property of the model. Weights are initialized in-process (random normal, mean 0, standard deviation 0.02) and trained in this repository. Checkpoints are written as `.safetensors` files at runtime and are not committed.

## Training data

The training and evaluation corpora are written for Maslow. They are a small, closed set of color and sky sentences and related templates (entities such as sky, grass, snow, coal, and sun; contexts such as clear day, night, and overcast; colors such as blue, green, white, yellow, and gray). They are not an open-domain dataset and are not scraped web text.

## Intended use

Research use only: study of a budget-aware gate, on-demand specialists, seeded grammar versus neural proposals, and fact verification on this closed corpus. `maslow verify` reads a retained-fact ledger and does not load weights. `maslow recall` answers a recognized query from the grammar and the ledger without loading weights. Unrecognized wording can activate the neural reader (the v0.9.4.7 local checkpoint, when present). That reading is an unverified proposal: it cannot answer and it is not stored. `maslow reconstruct` fills a consistent ledger record back into the grammar slot and does not load weights.

## Limitations

- This is not a product and not a general language model.
- It does not answer open-domain questions.
- A retained color is not treated as a verified fact. Mixed evidence can mark a record `contradicted`; a query then misses rather than answering.
- 99.4% was recorded in the scope files as a research target, not as a measured result. Do not treat any score in those files as a product claim.
- The planning specialist and the Doctor, Lawyer, and Librarian domain brains are stubs.
- Weights are not published yet.

## Evaluation

Evaluation is the locked protocol in `cargo test` and the corresponding `SCOPE_v*.md` file. A command passes when that protocol holds (for example, v0.9.5.1 requires that `sky|clear_day` is contradicted, `snow|overcast` is unverified, no weights are loaded, and no fact is invented; v0.9.5.2 reconstructs a consistent query into the grammar slot and refuses every other request without loading weights). This card does not invent accuracy metrics.

## License

Code, documentation, and future released weights: [Apache License 2.0](LICENSE).
