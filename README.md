# Maslow

[![CI](https://github.com/thatREAguy/Maslow/actions/workflows/ci.yml/badge.svg)](https://github.com/thatREAguy/Maslow/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-1.85%2B-orange.svg)](https://www.rust-lang.org/)

## Executive summary

Maslow is an experimental hybrid artificial intelligence architecture designed to fundamentally reduce the computational cost of acquiring, retaining and applying knowledge.

Unlike traditional large language models, which primarily encode knowledge within neural weights and repeatedly activate neural networks to process information, Maslow separates knowledge retention from neural inference.

Its neural system is selectively activated when unfamiliar information requires interpretation. Validated knowledge and learned patterns are then retained structurally, allowing future reconstruction without repeating the original neural computation.

Answers come from a fact ledger. A stored fact is marked `consistent`, `contradicted`, `unverified`, or `invalid`. A missing key is `absent`. When evidence conflicts, the fact is `contradicted` and the query is refused rather than answered with one of the values. A neural reading is a proposal. It does not become an answer until the ledger marks it `consistent`.

### Current results

These measurements are not interchangeable. The first is a scored paraphrase check. The second is a structural fill of equivalent sentences from derived frames.

- **1/20** unseen paraphrase semantic score, from a live `maslow route` run recorded in v0.10.28. The run used 100 mixed inputs, including 20 unseen semantic paraphrases. Each paraphrase was scored against expected fields that were written before the sentence was parsed. One of those 20 matched the expected fields. The other 19 were not stored and were not asserted. The matching sentence was not printed, so the run does not identify which sentence matched. One correct mapping is not paraphrase comprehension. On the same run, routing was 100/100, structural semantic was 60/60, and false assertions were 0.
- **40/40** equivalent sentences filled as structural, from `maslow consolidate` in v0.10.31. Eight frames were derived from 100 corrected exposures. The names were already registered. No reconstructed assertion was stored in the ledger. The reused labels included 55 corrections supplied by the harness, not discovered by the reader. This is not a new grammatical discovery, and it is not the same measurement as the 1/20 score above.
- **10,000+** structural fact records tested
- **1.5 µs** median structural recall latency
- **0** additional neural parameters required for corrective retention and structural generalization

These results were achieved on a consumer-grade Lenovo IdeaPad Slim 3 (15AMN8, model 82XQ) with approximately 6 GB of RAM (5.8 GB usable).

### Why it matters

Maslow challenges the assumption that increasing knowledge necessarily requires increasing neural model size.

If this architecture scales successfully, it could substantially reduce hardware requirements, inference costs, memory consumption and energy demand while enabling persistent, correctable knowledge acquisition.

### Where we stand

The core architectural principles have been demonstrated under controlled testing. The current focus is integrating these capabilities into a unified runtime and validating broader linguistic understanding at scale. General-purpose intelligence and large-model equivalence remain unproven.

The central thesis of Maslow is simple: learning may be computationally expensive, but applying what has already been learned should not be.

### Known limitations

The reader's role pointers can miss the word they are meant to read. On `blue stays on the day sky`, the entity role attended to `stays` rather than `sky` (0.813 on the replay file, 0.453 on the leading reader). On `blue by day is the sky`, both selected `sky`. On `day snow keeps not green`, the operation role selected `green`, not `not`. After further position training, the entity mass on that first sentence rose to 0.849 on `stays`, and the operation role still did not select `not`. See `SCOPE_v0.10.31.md`, lines 111 and 115. Planned work is to test whether this is a capacity limit of the 70,235-parameter reader and the 32-byte window, before trying more training recipes. That test has not been run.

In the v0.10.42 training-machine `close` run, the leading reader mapped `quartz is blue` to `snow|night|is|blue`. That proposal stayed unverified, with 0 witnesses, and was kept; it was not treated as evidence. The proposal is not the words of the input: `quartz` was not retained in it, and `night` is not in the sentence. See `SCOPE_v0.10.42.md`.

In the v0.10.43 training-machine `outside` run, sixteen unfamiliar sentences produced fourteen proposals. None of those proposals used the file vocabulary. They stayed unverified and were not witnesses. See `SCOPE_v0.10.43.md`.

Source: Maslow v0.10.72 ([https://github.com/thatREAguy/Maslow](https://github.com/thatREAguy/Maslow)), alongside reported experimental results. On the training machine a word-pooled side file scored relation 5/8, one above always predicting `is`. Full sentences were 3/8. No neural proposal was stored. The locked reader was not written.

Maslow is a public research project in Rust: a neuro-symbolic architecture implemented with Hugging Face Candle. A small language model interprets unfamiliar wording, and validated knowledge is retained in a structural fact ledger so later recall does not re-run the network. New facts can be entered and retrieved without fine-tuning the reader, which is continual learning without retraining, and that is how the project aims to reduce inference cost once knowledge has been checked. The implemented networks run on CPU, and the current-results figures were measured on consumer hardware with low RAM. When evidence conflicts or a fact is missing, Maslow refuses instead of guessing. Weights are trained from scratch in this repository; they are not derived from a pretrained model. The code is licensed under the [Apache License, Version 2.0](LICENSE). The weights will be released under the same license. None are published yet, because language training is in progress.

## Quick start

Rust 1.85 or later is required (the minimum supported version, tested in CI). From the repository root:

```
cargo test --release -- --test-threads=1
```

`--test-threads=1` is recommended because several tests write per-process files and spawn the same binary as a child. The current-results figures were measured on a Lenovo IdeaPad Slim 3 (15AMN8, model 82XQ) with approximately 6 GB of RAM (5.8 GB usable).

To try verification and the current request path without retraining, copy the example retained-fact table (this is not a weight file) and run the binary:

```
cp examples/maslow_v0947_structures.json .
cargo run --release -- verify
cargo run --release -- recall "day grass color?"
cargo run --release -- recall "day sky color?"
cargo run --release -- serve "what color is the grass during the day"
cargo run --release -- serve "coal holds black night"
cargo run --release -- serve "tell coal night"
```

`verify` reads `maslow_v0947_structures.json` once, when `maslow_v095_facts.json` does not already exist, and writes a ledger in the current directory. It does not load weights. `recall` answers a recognized query from the grammar and from consistent ledger values, without loading weights, and prints only the value or `MISS`. `serve` is the current request path (from v0.9.10). It needs that ledger; it does not create one. A query that binds is retrieved and spoken with its provenance. An assertion of a new color is written to the same ledger with provenance `entered`, and a later request can retrieve it in other supported wording. An existing contradicted key is not overwritten. `maslow reconstruct` was removed in v0.9.6.1. The example queries below use the grammar and the ledger, so no weights are loaded. On that example table, a real run of the release binary produced:

```
=== VERIFY LOAD === forwards 0 safetensors false interprets_sentences false keys 5
  grass|clear_day [consistent] -> green
  sky|clear_day [contradicted] -> REFUSE
  snow|overcast [unverified] -> REFUSE
  sun|clear_day [consistent] -> yellow
  coal|clear_day [absent] -> REFUSE
PASS: retrieval used the ledger only.

=== VERIFY v0.9.5.1 ===
Retained: 4. Consistent: 2. Contradicted: 1. Unverified: 1. Invalid: 0. Created: 0. Forwards: 0.
The ledger is the only stored answer. A refused key is not a count. The answer key was not read. No weights were loaded.
  grass|clear_day [consistent] -> green
  sky|clear_day [contradicted] -> REFUSE
  snow|overcast [unverified] -> REFUSE
  sun|clear_day [consistent] -> yellow
  coal|clear_day [absent] -> REFUSE
PASS: verification did not train, did not load weights, and did not invent a fact.
This is not a claim that the retained colors are true. This is not a 99.4% result.
```

```
$ maslow recall "day grass color?"
green

$ maslow recall "day sky color?"
MISS

$ maslow serve "what color is the grass during the day"
consistent seeded: day grass is green

$ maslow serve "coal holds black night"
entered coal|night black

$ maslow serve "tell coal night"
consistent entered: night coal is black
```

Day sky is a miss because the ledger marks `sky|clear_day` as contradicted: the retained value is blue, and the evidence set also includes "day sky is green". A retained color is not treated as a verified fact. Night coal answers after the enter step because that record is consistent and its provenance is `entered`.

A full `maslow local` run trains the in-service reader and writes its own structures and checkpoint files. Later commands such as `breadth`, `localcue`, `contrast`, `questions`, and `shift` train candidates or lessons beside that reader; those files are not a promotion. Those artifacts, and other `maslow_*` outputs from commands run in the repository root, are gitignored. Run the binary with no arguments to list commands.

## Architecture

The gate decides whether a specialist may run, and unloads it when it should be dormant. The language specialist is a from-scratch Candle `TinyTransformer` (width 64, byte vocabulary 256, maximum sequence length 32, 4 heads, 84,800 parameters, locked in tests). The typed compiler used by later experiments has 69,915 parameters, or 70,235 with role vectors. The in-service reader is that 70,235-parameter role model at pointer weight 0.50, first locked as v0.9.4.7 (`maslow local`) and committed through the gate in v0.9.11. Later locks train candidates beside it and do not replace it. A score is not a promotion.

From v0.9.4.9, a seeded grammar answers a sentence it recognizes. v0.9.5.1 stores answers in a ledger (`maslow_v095_facts.json`). A consistent query is spoken through the existing grammar slot `{w} {e} is {v}`; that sentence is computed for the reply and is not written into the ledger. `maslow reconstruct` and `reply` were removed in v0.9.6.1. The current request path is `maslow serve` (v0.9.10): a sentence is read by the structural binder, then the grammar; a query that binds is retrieved from the ledger and spoken with its provenance; a new authorized color can be entered and later retrieved in other wording. An unresolved sentence does not invent an answer.

v0.10.0 opened a language-expansion foundation. `maslow foundation` (v0.10.2) runs a closed synthetic set past color and sky, tracks an active-parameter residual, and routes Librarian and Doctor through one ledger. `maslow scale` (v0.10.21 through v0.10.25) times admission of structural facts, including ten thousand facts whose expected answers are written before parsing. Structural entities may be `n` plus four digits. `maslow diverse` (v0.10.26) checks diverse structural knowledge without opening the reader. `maslow hops` (v0.10.27) walks separately stored links for two, three, and four steps and refuses a broken link instead of skipping it; the reader opens only after the grammar fails, and an unseen mapping is not admitted. That walk does not establish general paraphrase or an arbitrary number of hops. v0.10.28 is implemented: one interface over 100 mixed inputs; structural hits do not open the reader; unseen paraphrases scored 1/20 and the misses were not asserted. v0.10.29 through v0.10.31 score fields, revise readings, and derive frames from corrected exposures. In v0.10.31, eight derived frames filled forty equivalent sentences and stored no fact; the parser was not taught the frames; no candidate is promoted. The five named entities and the locked reader are unchanged. The planning specialist and the Lawyer brain are still stubs. The implemented networks use FP32; quantization is a possible future optimization. The v0.10.1 deployment targets — a laptop plus about 1.5 TB of INT4 storage, and a phone plus 8 GB USB stretch target — are a reference, not an achieved result.

Details are in [MODEL_CARD.md](MODEL_CARD.md). `ARCHITECTURE.md` and `NEXT_PHASE.md` describe earlier phases.

## Project status

The locked research tip is **v0.10.72**. `slice` has been run on the training machine. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.72.md`. The v0.9.4.7 reader stays in service. No candidate has been promoted. The v0.10.1 deployment targets are not achieved.

Language training is in progress. Model weights, checkpoints, and runtime experience or structure files are not committed.

## What this is not

- Not a product and not a hosted API.
- Not an open-domain language model.
- Not a 99.4% claim. That figure appears in the scope files as a research target for size reduction (about 167×), not as a measured result.

## Open weights

Weights are trained from scratch in this repository, on corpora written for Maslow (a small, closed set of color and sky sentences and related templates). They will be released under Apache-2.0 alongside the code. Until that release, this is an open-source codebase with no published checkpoints. See [MODEL_CARD.md](MODEL_CARD.md).

## Roadmap

Current work is language training toward a public weight release under Apache-2.0. The locked experiment record is the `SCOPE_v*.md` files. [NEXT_PHASE.md](NEXT_PHASE.md) is an earlier planning note; it is not a schedule.


## Versioning

The Cargo package version is `0.1.0` (`Cargo.toml`). Research milestone versions, such as v0.10.72, are recorded in the `SCOPE_v*.md` files and in [CHANGELOG.md](CHANGELOG.md). Those two series are independent; a research lock does not bump the crate version.

## Citation

Please cite this repository if you use it. Metadata is in [CITATION.cff](CITATION.cff).

```
@software{godsil_maslow_2026,
  author = {Godsil, Elijah},
  title  = {Maslow},
  year   = {2026},
  url    = {https://github.com/thatREAguy/Maslow},
  license = {Apache-2.0},
  version = {0.10.70}
}
```

## Contributions

Feedback, issues, and [Discussions](https://github.com/thatREAguy/Maslow/discussions) are welcome. Pull requests are not being accepted yet; see [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Copyright 2026 Elijah Godsil. Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

To report a vulnerability, see [SECURITY.md](SECURITY.md).
