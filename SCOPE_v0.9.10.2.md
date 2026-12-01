# Maslow v0.9.10.2 — Restore, provenance, and a measured request

**Status:** locked. No new parameters.

An unresolved sentence restores `maslow_language.safetensors` when that file is a checkpoint. It does not construct a fresh model. A missing or unreadable file is a refusal.

A retrieved answer says `entered`, `seeded`, or `verified` from the record's provenance. An entered color stays entered. `verified` is only spoken when the record already says so.

`what color is the grass during the day` uses the color ledger. `what does the snow do at night` uses the action ledger. Neither stores a sentence.

The serve report records elapsed time, completed requests, refusals, constructions, restores, and peak resident memory.
