# Maslow v0.9.5 — Independent fact verification

**Status:** locked. Commands: `maslow.exe verify`, `maslow.exe verify load`, `maslow.exe verify invalidate <subject|context>`.

**Starts after:** v0.9.4.10, confirmed at `196cf25`. No language training. v0.9.4.7 stays the leading reader. This command does not write `maslow_v0947_*`, `maslow_v0949_*`, or `maslow_v09410_*`.

## What is being separated

| Piece | Who does it | What it does not do |
|---|---|---|
| Interpretation | The seeded grammar | It does not decide that a fact is true. |
| Verification | This ledger | It does not load weights and it does not read `allowed`. |
| Retrieval | `verify load` | It does not parse and it does not re-check evidence. |
| Computation | Nothing in this version | The neural reader stays unloaded. |

A retained value is not a verified fact. Each record carries the subject, the relation `typical_color`, the context, the value, the provenance file, the evidence sentences, and a status.

| Status | Meaning | Retrieval |
|---|---|---|
| `consistent` | Every evidence sentence for that key parses to the retained color. | Returns the color. |
| `contradicted` | Evidence parses to more than one color. | Miss. The value is kept on the record. |
| `unverified` | The structure file has the value and no evidence sentence was supplied. | Miss. |
| `invalid` | Invalidated by key. Other records are untouched. | Miss. |

Evidence is not taken from the answer key. A sentence that names a color the file does not hold does not create a fact. Invalidation does not open a checkpoint and does not change a weight.

This does not establish that the sky is blue. It establishes whether the retained record still agrees with the evidence held for it.
