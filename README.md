# Maslow

Maslow is a public research project in Rust. It is licensed under the [Apache License, Version 2.0](LICENSE).

It studies a budget-aware hierarchical gate that loads specialists only when residual budget allows. The language specialist is a custom decoder-style transformer (`TinyTransformer`) implemented with Hugging Face Candle primitives. Weights are initialized and trained in this repository; they are not derived from a pretrained model. Language training is in progress. Model weights, checkpoints, and runtime experience or structure files are not committed.

The training and evaluation corpora are written for Maslow. They are a small, closed set of color and sky sentences and related templates, not an open-domain dataset.

## Status

The locked research tip on `main` is **v0.9.5.1**: one ledger. `maslow_v095_facts.json` is the only authority for a stored answer. `maslow_v0947_structures.json` is read once, when that ledger does not exist yet; a later `verify` does not rebuild it. A query answer is the ledger value, and only when the status is `consistent`. `invalid` survives the next `verify`. This command does not train; language weights stay frozen. v0.9.4.7 remains the leading reader.

Earlier locked steps that this work still uses:

- **v0.9.4.7** (`maslow local`) remains the leading reader: one-word local registers at pointer weight 0.50.
- **v0.9.4.9** answers with a seeded grammar when the sentence is recognized. Weights are used only after a grammar refusal, and only as a compiler read.
- **v0.9.4.10** treats a neural reading as a proposal. It does not answer and is not kept. The grammar path validates the record and then resolves the fact table with no weights.

The planning specialist and the Doctor, Lawyer, and Librarian domain brains are still stubs.

`ARCHITECTURE.md` and `NEXT_PHASE.md` describe earlier phases of the project. The `SCOPE_v*.md` files are the locked experiment records. `SCOPE.md` is the original v0.1 scope lock.

## Build

A recent stable Rust toolchain is required (the locked crates currently need 1.88 or later). From the repository root:

```
cargo test -- --test-threads=1
```

`--test-threads=1` is recommended because several tests write per-process files and spawn the same binary as a child.

Run the binary with no arguments to list experiment commands. Several commands write checkpoints and JSON reports into the current working directory, including `maslow_language.safetensors`, `maslow_experience.json`, `maslow_structures.json`, versioned `maslow_v0947_*` and `maslow_v095_*` files, and similar artifacts from earlier commands. Those paths are listed in `.gitignore`.

## Contributions

This repository is public and open source, but it is not accepting contributions, issues, or pull requests yet. Please treat it as read-only until the basics are covered. A contributions guide will be added when that changes.

## License

Copyright 2026 Elijah Godsil. Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
