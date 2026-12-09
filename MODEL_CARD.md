# Maslow model card

Status: **weights are published** under Apache-2.0 in [`weights/`](weights/), the same license as the code. Language training is in progress. They are trained from scratch in this repository and are not derived from a pretrained model.

This card describes the models implemented in the source. It does not report unpublished training scores.

## Model details

- **Name:** Maslow
- **Author:** Elijah Godsil
- **Type:** research prototype
- **Framework:** Rust, [Hugging Face Candle](https://github.com/huggingface/candle) (`candle-core`, `candle-nn`)
- **Current research tip:** v0.10.167. `areas` ran on the training machine. The log matches the published weights. Nothing was trained. Structural queries were 60 of 60 with forwards 0. The second area opened 0 times on those queries. The seated file was 0 of 20. The clause-and-stem file then hit 20 of 20. That is the existing path. `new result false.` The paraphrase benchmark stays open. The three recorded hashes held. Step 4 is not this command. This is not autonomous learning. v0.10.166. `close4` ran. Nothing was trained. The architecture stayed one block, a 32-byte window, and 70,235 parameters. The seated SHA-256 stayed `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. The locked SHA-256 stayed `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. The hashes differ. The locked file was not overwritten. All four phases closed on the bare eight. Forwards were 16. `step 4 closed true.` This is not a generalization result. The unseen route paraphrases stay open: closed-head 1 of 20 on the locked reader and the route checkpoint, and 0 of 20 from `route` on the earlier seated reader. The fresh suite was not rescored. `tahr is gray at cay` was not in the eight. `route` then opened the seated file and scored paraphrase semantic 0 of 20 from the mean of `point_split`. That is not the closed-head 1 of 20. Structural semantic was 60 of 60. Structural forwards were 0. The earlier seated reader was already 0 of 20 on this line. `peak` did not train these paraphrases. Nothing was trained. The benchmark stays open. The old promotion sentence is not a promotion. INT4 was not run. Scaling was not run. This is not autonomous learning. The bytes in `weights/` under the old installed name are the reader from before this seat. Four live means were `consistent` and served on the structural route, forwards 0. Reload reconstructed them with the reader closed. One opposing document left each `contradicted` with an empty surface. Fields are closed. This is not a new generalization. INT4 was not run. Scaling was not run. Step 4 is not closed. The original twenty are not this score. `three` ran and did not train. The 70,235-parameter reader stayed frozen. `what is mara at saltflat` was `refused` on the structural route. Serve forwards 0. Fallback false. The second forward was `mara|saltflat|is|gray` and was not admitted. Standing stayed `contradicted`. Reload forwards 0. Phase 3 is closed. This is not a new generalization. The four consistent field cycles were not run by that command. Step 4 is not closed. The original twenty are not this score. `two` ran and did not train. The 70,235-parameter reader stayed frozen. The matching gray document did not restore `mara|saltflat|is|gray` after `blue`. Both colors stayed `contradicted`. Restored false. Reload forwards 0. Phase 2 is closed. This is not a new generalization. Phase 3 was not run. Step 4 is not closed. The original twenty are not this score. `one` ran and did not train. The 70,235-parameter reader stayed frozen. `mara is gray at saltflat` was `mara|saltflat|is|gray` on both poolings. The live mean was admitted. `blue` left it `contradicted`. A copy did not count. Reload forwards 0. The agreeing file was not sent. Phase 1 is closed. Phase 2 was not run. Step 4 is not closed. The original twenty are not this score. `rows` ran and did not train. The 70,235-parameter reader stayed frozen. The mass regression held. On 24 new sentences the operation word was `is` or `not` on 22 of 24 sums and 23 of 24 means. `indri` stayed on orange. `loris` was yellow on the sum only. Four new negatives kept `not`. The recorded lost negations still stand. No sentence was selected. Phase 1 was still open. The original twenty are not this score. `mass` ran and did not train. Hue's recorded miss was not rewritten: operation word `white` on both poolings. Seen affirmative operation was `is` on 6 of 7 sums and 7 of 7 means. Seen negative operation was `not` on 4 of 4. On 16 new pairs, operation `is` was 11 of 16 sums and 14 of 16 means, and operation `not` was 13 of 16 on both. The color won 1 of 32 and the mean did not overturn it. No sentence was selected. The read printed PASS. The parent rejected its own wording and did not reload. The original twenty are not this score. `hue` ran and did not train. `addax is white at coulee` was read as `addax|coulee||white` on both sum and mean. The operation word was `white`, not `is` and not `not`, so the relation was empty. Admitted 0. The color clash was not applied. That is a miss, not a blocked color. That run did not close phase 1. Phases 2 and 3 were not run. The last `route` score is still v0.10.135 `stand`. On the seated 70,235-parameter file, `route` scored the original twenty at 0 of 20, with structural semantic 60 of 60, structural forwards 0, and false assertions 0. That is not the 20/20 clause-and-stem score. `hyrax` and `serval` were corroborated by a file that was not the input, reconstructed after restart, and then denied. `nyala` stayed `contradicted`. `bongo is green at playa` was read as `bongo|playa||green` and was not admitted. Phases 2 and 3 are not built. The reader is not trained. The four frozen step-4 rows stay failed. The earlier untouched count stays 16 of 22. The closed-head score on the route paraphrases stays 1 of 20. The weights are published under Apache-2.0 in [`weights/`](weights/). This is not autonomous learning. The v0.10.1 deployment targets are not achieved.
- **Leading reader:** the 70,235-parameter role model at pointer weight 0.50, first locked as v0.9.4.7. `seated` opens `maslow_v01119_own.safetensors` when that file is present, ahead of the 122,011-parameter route file. The locked checkpoint was not overwritten. `serve` does not open either file.

Two networks appear in the locked tests:

| Model | Role | Architecture | Parameters (locked in tests) |
|---|---|---|---|
| Byte-level `TinyTransformer` | Early language specialist | Decoder-style block: token and position embeddings, one multi-head attention block, feed-forward network, language-model head | 84,800 |
| Typed compiler | Semantic compiler / leading reader backbone | Same block width, plus typed heads; v0.9.4.2 and later add five 64-dimensional role vectors | 69,915 typed; 70,235 with role vectors |

The language specialist is constructed as `TinyTransformer::new(64, 256, 32, 4, device)`: width 64, byte vocabulary 256, maximum sequence length 32, 4 heads. Layer-norm tensors are created as constants and are not part of the 84,800-parameter varmap count (see `SCOPE_v0.9.1.md`).

The implemented networks use FP32. Quantization is a possible future optimization, not a current property of the model. Weights are initialized in-process (random normal, mean 0, standard deviation 0.02) and trained in this repository. Checkpoints are written as `.safetensors` files at runtime. The published files are committed in `weights/`. The seated reader is a separate file from the older installed reader.

| File | Parameters | Role | SHA-256 |
|---|---|---|---|
| `weights/maslow_v01119_own.safetensors` | 70,235 | Installed reader | `5df7e6bcf86098bc189eaaf6be5698e74af125f32d1f492b683652c86e728475` |
| `weights/maslow_v01166_seated.safetensors` | 70,235 | Seated reader from the bare-eight close. Not the older installed file. | `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30` |
| `weights/maslow_v0947_00910001_val.safetensors` | 70,235 | Locked checkpoint | `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942` |
| `weights/maslow_v01110_route.safetensors` | 122,011 | Route file | `306635289adfa508ccbfda0880c3575f498aa6113d18264572c6b13ea71abfe6` |
| `weights/maslow_language.safetensors` | 84,800 | Language file, not the seated reader | `bbbed53d986ac2474ee8ca257cd0f3eac38c484d6f1babb147683fb28cba94a2` |

## Training data

The training and evaluation corpora are written for Maslow. The reader corpus is a small, closed set of color and sky sentences. From v0.10.4 the foundation grammar also checks a second closed set of 3,705 canonical sentences. A fact is an entity, a context, a relation, and an outcome. A conflict is reported inside its own context. An eligible attribute is not discarded with a contradicted compound. v0.10.25 also admits structural entities of the form `n` plus four digits, from `n0000` to `n9999`. Those ids are not given to the neural reader. Neither set is scraped web text.

## Intended use

Research use only: study of a budget-aware gate, on-demand specialists, seeded grammar versus neural proposals, and fact verification on this closed corpus. `maslow verify` reads a retained-fact ledger and does not load weights. `maslow recall` answers a recognized query from the grammar and the ledger without loading weights. `maslow serve` is the current request path: a query that binds is retrieved from the ledger and spoken with its provenance; a new authorized color can be entered and later retrieved in other wording. `maslow foundation` and `maslow scale` run the earlier v0.10 harnesses. `maslow diverse` and `maslow hops` run the v0.10.26 and v0.10.27 checks. `maslow reconstruct` was removed in v0.9.6.1.

## Limitations

- This is not a product and not a general language model.
- It does not answer open-domain questions.
- A retained color is not treated as a verified fact. Mixed evidence can mark a record `contradicted`; a query then misses rather than answering.
- 99.4% was recorded in the scope files as a research target for size reduction (about 167×), not as a measured result. Do not treat any score in those files as a product claim.
- The planning specialist and the Lawyer brain are stubs. Librarian and Doctor declare required specialists and share one ledger in the foundation harness.
- The weights are published under Apache-2.0 in [`weights/`](weights/).
- The foundation command's peak of 70,235 parameters is a budget reservation, not a loaded model.
- v0.10.26 checks diverse structural knowledge without opening the reader. v0.10.27 walks separately stored links for two, three, and four steps, refuses a broken link instead of skipping it, and recalls one labeled reading after the checkpoint is removed. The walk does not establish general paraphrase or an arbitrary number of hops; it stops at six and only `holds`, `blocks`, and `follows` are links. An unseen sentence may be mapped by the reader, but that mapping is not admitted and is not scored as understanding. The locked reader opens only when the grammar does not apply. The trained v0.9.4.7 file is not replaced. That comparison has not been measured, so no candidate is promoted.
- v0.10.28 is a direction lock and is not implemented.

## Evaluation

Evaluation is the locked protocol in `cargo test` and the corresponding `SCOPE_v*.md` file. A command passes when that protocol holds. v0.10.27 passes when the written hop answers match, a broken link is not skipped, an unseen sentence is not admitted, and reload says the labeled fact without the checkpoint. A mapping alone is not counted as understanding. This card does not invent accuracy metrics.

## License

Code, documentation, and weights: [Apache License 2.0](LICENSE).
