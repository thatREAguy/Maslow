# Maslow v0.10.3 — Context and the whole grammar

**Status:** locked. v0.9.4.7 remains the sole leading neural reader. No candidate is promoted. The v0.10.1 deployment targets are not achieved. This is not a 99.4% result.

**Starts after:** v0.10.2. That harness tested 130 of the sentences its parser already allowed, and it rebuilt `oak is hot` from a fact whose context was `dawn`.

Command: `maslow.exe foundation`.

A stored context is part of the sentence. `oak` / `dawn` / `is` / `hot` rebuilds `oak is hot at dawn`. The same holds for a negation and for two attributes. The parser accepts those three forms. The surface is still not stored.

The canonical space is 3,685 sentences: the previous 3,285, plus 400 contextual assertions. Each expected skeleton is written by the enumerator, not by the parser. `cargo test` checks every one. A grammar score is not a better reader.

The reported peak of 70,235 is a reservation. The wide budget of 200,000 can hold it. The tight budget of 50,000 refuses it. The reader is not loaded, and a proposal is not stored.

A score is not a promotion.
