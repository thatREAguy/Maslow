# Example retained structures

`maslow_v0947_structures.json` is a small retained-fact table in the format written by `maslow local` (v0.9.4.7). It is not a weight file.

`maslow verify` reads this file once, when `maslow_v095_facts.json` does not already exist, and builds a ledger from it. The `allowed` map is the seeded answer key and is not read. To try the verification commands and the current request path without retraining:

```
cp examples/maslow_v0947_structures.json .
cargo run --release -- verify
cargo run --release -- recall "day grass color?"
cargo run --release -- recall "day sky color?"
cargo run --release -- serve "what color is the grass during the day"
cargo run --release -- serve "coal holds black night"
cargo run --release -- serve "tell coal night"
```

Copy into the current working directory. Those commands write `maslow_v095_*.json` next to the copied file. `serve` needs that ledger; it does not create one. `maslow reconstruct` was removed in v0.9.6.1.
