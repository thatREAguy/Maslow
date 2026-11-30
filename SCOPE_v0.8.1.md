# Maslow v0.8.1 — Measurement corrections

**Starts after:** v0.8 structural memory, preserved on branch `v0.8` at `aec89a8`.

v0.8 remains the research milestone for structural memory. This patch does not add composition, a second neural specialist, or a 99.4% claim. The four arithmetic executions are seeded Rust. They are not neural activations.

## Corrections

| v0.8 measurement | v0.8.1 |
|---|---|
| One lookup counter incremented before the hit test | `lookup_attempts` and `lookup_hits` are separate. A hit is only a stored executor fact. |
| Reconstruction and the executor called the same function | `apply_rule` and `execute_seeded` do not call each other. Reconstruction cost is 1. Executor cost is 8. Neither is a gate charge. |
| A bad reconstruction could still return a number | Evidence that claims a rule and does not verify is refused. The number is not returned and the executor is not called. |
| Reconstructed answers were inserted into RAM | Reconstruction is computed from the verified rule and is not stored. A second phrasing is reconstruction again, not lookup. |
| The structural path did not ask the gate | A miss calls `MaslowGate::authorize_executor`, which charges 50 inference credits and refuses when language weights are resident or the available budget (budget minus the 1,000 core reserve) is below 50. |
| A rule was a bare example counter | A rule is acquired only when its evidence list has at least two facts and each fact matches `apply_rule`. Loading an acquired rule without that evidence refuses the file. |

## What stays seeded

The phrase normalizer and the arithmetic executor are seeded. They do not count as learned knowledge. A concrete fact is acquired only after an authorized execution. A rule is acquired only after two distinct verified examples of the same operation.

## Benchmark

`maslow.exe structures`, then `maslow.exe structures load`.

The structure command passes only when lookup hits are a strict subset of attempts, reconstruction cost equals the reconstruction count, the executor runs 4 times at cost 32, both operations are 2 before the rule and 0 after, refused reconstructions are 0, held-out pairs are complete, stored facts stay 4, neural activations and peak neural parameters are 0, the structure file is smaller than the request text, and the gate spent exactly 200 credits.

`structures load` answers `0 plus 0` from lookup, spends no credits, and leaves the executor and the language specialist at 0.

An older `maslow_structures.json` that stores `distinct_examples` without evidence is refused. Run `structures` again before `structures load`. Do not run `save` for this check.

## Out of scope

- Structural composition of `(a + b) * c` (that is later work, not this patch)
- A second neural specialist
- Any change to the language checkpoint
- Any claim that 99.4% has been measured
