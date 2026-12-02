# Changelog

Research locks are recorded in the `SCOPE_v*.md` files. The Cargo package version in `Cargo.toml` is `0.1.0`. That package version is separate from the research milestone versions listed below (v0.9.x and earlier). Dates below are the lock-commit dates in this repository.

## Unreleased

- Apache-2.0 license, `NOTICE`, `Cargo.lock`, CI, and open-source documentation.
- Weights remain unpublished while language training is in progress. They will be released under Apache-2.0.

## v0.10.28 — 2026-12-02

Direction locked, not implemented. The next test is one interface over 100 mixed inputs: structural queries, unseen paraphrases, multi-hop paths, contradicted or incomplete paths, and unknown inputs. The reader stays at 70,235 parameters. This is not a 99.4% result.

## v0.10.27 — 2026-12-02

Separate facts can be walked two, three, and four steps. A broken link is refused instead of skipped. The reader opens only when the grammar does not apply, and an unseen paraphrase is not admitted. The live run mapped that unseen sentence and still refused to store it. The fields were not scored. This is not a 99.4% result.

## v0.10.26 — 2026-12-02

Diversity without a new reader. A recognized paraphrase is one fact, an unrecognized sentence is not stored, four contradictions stand together, and a composed answer uses two stored facts without writing a third. This is not a 99.4% result.

## v0.10.25 — 2026-12-02

Ten thousand structural facts. The expected answer is written before the parser runs. One-at-a-time admission and batch admission are both timed. Structural ids are `n` plus four digits. The named grammar and the 70,235-parameter reader are unchanged. This is not a 99.4% result.

## v0.10.24 — 2026-12-02

The thousand-fact ledger is unchanged. Admission reevaluates only the slot the new evidence touches, and the batch is adjudicated once. A one-at-a-time admission of the same sentences must match. v0.9.4.7 is not replaced. This is not a 99.4% result.

## v0.10.23 — 2026-12-02

One thousand ledger facts. Every stored fact is checked through a query. The inventory hash includes evidence and withdrawal seals. Acquisition time, load time, and the median and 95th percentile of the queries are printed. A torn file keeps the later contradiction. v0.9.4.7 is not replaced. This is not a 99.4% result.

## v0.10.22 — 2026-12-02

One hundred facts. Five labeled sentences go to the locked reader and ninety-five go to the ledger. A verified neural fact is said. A contradicted one is not. Recovery keeps the latest generation, so a torn file does not restore a rejected claim. v0.9.4.7 is not replaced. This is not a 99.4% result.

## v0.10.21 — 2026-12-02

Ten facts. Five are offered to the locked reader and five are written to the ledger. Those counts stay separate. The seven baseline measurements are reported, and adjudication time is only measured. v0.9.4.7 is not replaced. This is not a 99.4% result.

## v0.10.20 — 2026-12-02

A copy of a document cannot withdraw a claim. Recall is checked through the query. Grammar facts and document facts share one family conflict rule. A torn ledger falls back to the last complete copy. v0.9.4.7 is not replaced. This is not a 99.4% result.

## v0.10.19 — 2026-12-02

One ledger carries one fact from an unverified neural reading through support, contradiction, and an author withdrawal. Each stage is a separate process. Structural stages do not open the reader. v0.9.4.7 is not replaced. This is not a 99.4% result.

## v0.10.18 — 2026-12-02

A trailing newline is not a second source. A different file cannot retract a claim; only the original document can withdraw it. Standing is judged by attribute family, not only by color. Acquire continues an existing ledger. The three case reloads are separate processes. v0.9.4.7 is not replaced. This is not a 99.4% result.

## v0.10.17 — 2026-12-02

Disagreeing evidence is kept, and standing is recalculated from it after restart. A later file can retract a claim it did not make. Blue at day and dark at night can both stand. `acquire-cases` runs the absent, agreeing, and contradicting acquisitions in isolated directories and reloads each one without the checkpoint. v0.9.4.7 is not replaced. This is not a 99.4% result.

## v0.10.16 — 2026-12-02

A renamed source is not a new source. External file bytes are the only second source, and this command does not write them from the prediction. A conflicting file contradicts the neural claim. Both forwards are reserved before the model opens. Reload asserts a verified fact and does not assert an unverified one. v0.9.4.7 is not replaced. This is not a 99.4% result.

## v0.10.15 — 2026-12-02

A repeated wording is one claim. An unmapped reading is not stored. A mapped reading stays unverified until a different source confirms the same skeleton, and the next process says that fact without the checkpoint. v0.9.4.7 is not replaced. This is not a 99.4% result.

## v0.10.14 — 2026-12-02

The local checkpoint is opened only after the gate allows it, and released afterward. The stored proposal is the classified skeleton, not a prepared entity. Two compatible observations can make an unverified attribute consistent. A second process reloads the ledger with the checkpoint absent. v0.9.4.7 is not replaced. This is not a 99.4% result.

## v0.10.13 — 2026-12-02

One session can take a structural denial and, when a local checkpoint is already present, one in-domain reading. The reading stays unverified and is not said after restart. A missing checkpoint is not replaced with a fresh specialist. v0.9.4.7 is not replaced. This is not a 99.4% result.

## v0.10.12 — 2026-12-02

The session ledger reloads. A proposal comes from the unloaded gate specialist and a query of it says nothing. One new observation stays unverified. A question is not admitted. The same evidence twice does not count. `standing` includes the relation. The trained reader is not loaded. This is not a 99.4% result.

## v0.10.11 — 2026-12-02

One ledger answers every question in the run, and the answer includes the conflict. A proposal with no evidence stays unverified. Evidence is required before a fact is said. The trained reader is not loaded, and a fresh specialist is not used in its place. Process RSS is optional and is not per-specialist memory. v0.9.4.7 is not replaced. This is not a 99.4% result.

## v0.10.10 — 2026-12-02

An unverified compound with no evidence stays unverified after reload and is refused. Structure is tried before the specialist. Parameter bytes and process peak RSS are reported separately, with the load latency. v0.9.4.7 is not loaded and not replaced. This is not a measured reader result and not a 99.4% result.

## v0.10.9 — 2026-12-02

A familiar sentence does not load a specialist. An unfamiliar sentence loads the live gate specialist, measures its parameters and weight bytes, and unloads it. A budget miss refuses before construction. A failed forward still releases the weights. A proposal is not stored. v0.9.4.7 is not loaded and not replaced. This is not a measured reader result and not a 99.4% result.

## v0.10.8 — 2026-12-02

A conflict report stays inside its context. Two independent denials are not one temperature conflict. An eligible attribute inside a contradicted compound is said on its own. v0.9.4.7 is not loaded and not replaced. This is not a measured result and not a 99.4% result.

## v0.10.7 — 2026-12-02

A difference is not a contradiction. Repeated evidence is not extra support. A standing on disk is recomputed from the evidence. A query returns the eligible facts and names an unresolved conflict instead of refusing the eligible fact or saying the conflicted values. v0.9.4.7 is not loaded and not replaced. This is not a measured result and not a 99.4% result.

## v0.10.6 — 2026-12-02

A contradiction is a second value inside one attribute family, or an assertion that the evidence also denies. `hot` and `open` can both be true. `hot` and `cold` cannot. A compound such as `hot and shut` is not a contradiction with itself. v0.9.4.7 is not loaded and not replaced. This is not a measured result and not a 99.4% result.

## v0.10.5 — 2026-12-02

Evidence decides whether a fact may be said. A contradiction is kept and refused. A different context is not a contradiction. A negation is retrieved as a negation. An unverified record is not presented as known. The ledger standings reload. v0.9.4.7 is not loaded and not replaced. This is not a measured result and not a 99.4% result.

## v0.10.4 — 2026-12-02

Context chooses the fact. `oak is hot at dawn` and `oak is cold at frost` stay two records. An unqualified query returns both. A context with no fact is missing knowledge, not a stored sentence. v0.9.4.7 is not loaded and not replaced. This is not a measured result and not a 99.4% result.

## v0.10.3 — 2026-12-02

Context stays on the rebuilt sentence, and the foundation command checks all 3,685 canonical sentences against skeletons the parser did not build. The 70,235 peak is labeled a reservation. v0.9.4.7 is not loaded and not replaced. This is not a measured result and not a 99.4% result.

## v0.10.2 — 2026-12-02

Foundation harness. Closed synthetic skeletons past the color set, an active-parameter residual, Librarian and Doctor on one ledger, and a candidate that cannot promote unless all five v0.10 criteria hold. Command: `maslow foundation`. The v0.9.4.7 reader is not loaded and not replaced. This is not a measured result and not a 99.4% result.

## v0.10.1 — 2026-12-01

Deployment targets for active neural scarcity. Persistent reference (not an achieved result). Intermediate win: laptop + ~1.5 TB INT4 external drive for ~3 T total capacity with tiny active subset. Stretch target: phone + 8 GB USB for capability-equivalent via extreme modularity. Pure Rust, INT4 required. v0.9.4.7 remains the sole leading neural reader. No promotion of candidates.

## v0.10.0 — 2026-12-01

Language Expansion Foundation. Synthetic compositional data, reconstructive skeletons, active-parameter tracking under the gate, BrainFramework routing, parallel candidate training, and an expanded evaluation protocol. v0.9.4.7 remains the sole leading neural reader. No candidate is promoted in this lock. This is not a frontier claim.

## v0.9.5.2 — 2026-12-01

Structural reconstruction. A recognized query whose ledger status is `consistent` is filled back into the grammar slot `{w} {e} is {v}`. The sentence is computed on the request and is not written into the ledger. Asserts, negations, unrecognized wording, and any record that is not consistent are refused, and no weights are loaded. Command: `maslow reconstruct`. No training; v0.9.4.7 remains the leading reader.

## v0.9.5.1 — 2026-12-01

One ledger. `maslow_v095_facts.json` is the only authority for a stored answer. The v0.9.4.7 structures file is read once, when that ledger does not exist yet.

## v0.9.5 — 2026-12-01

Independent fact verification. A retained value is not treated as a verified fact. No training.

## v0.9.4.10 — 2026-12-01

A neural reading is a proposal. It does not answer and is not kept.

## v0.9.4.9 — 2026-12-01

Seeded grammar answers when it recognizes the sentence. Weights are used only after a grammar refusal, and only as a compiler read.

## v0.9.4.8 — 2026-11-30

Operation cue, fresh reserve, and word cache. Does not replace the v0.9.4.7 local reader.

## v0.9.4.7 — 2026-11-30

Leading reader. One-word local registers at pointer weight 0.50. Parameter count locked at 70,235.

## v0.9.4.6 — 2026-11-30

Entity word register: store only the entity word.

## v0.9.4.5 — 2026-11-30

Word registers.

## v0.9.4.4 — 2026-11-30

Pointer-weight sweep.

## v0.9.4.3 — 2026-11-30

Pointer loss, so role registers land on their words.

## v0.9.4.2

Role registers (70,235 parameters: 69,915 plus five 64-dimensional role vectors).

## v0.9.4.1

Field independence.

## v0.9.4

Compositional semantic learning on a closed color/sky corpus. Typed compiler stays at 69,915 parameters.

## v0.9.3

Semantic generalization: unseen wording and held-out cells.

## v0.9.2

Convergence diagnostic. Byte specialist 84,800 parameters; typed compiler 69,915.

## v0.9.1

Typed semantic compilation.

## v0.9

Semantic compiler.

## v0.8.1 — 2026-11-30

Measurement corrections for structural memory (lookup hits, evidence, executor cost).

## v0.8 — 2026-11-30

Structural memory. The `v0.8` branch records an earlier point in this work; the lock is this dated commit.

## v0.7

Specialist dormancy.

## v0.6

Persistent learning cycles.

## v0.5.3 through v0.5 — 2026-11-29

Language-learning experiments, methodology corrections, and the restored gate (`v0.5.2`, `v0.5.1`, `v0.5`). Tag `v0.5.5` exists on the history.

## v0.4 — 2026-11-29

Experimental validation.

## v0.3 — 2026-11-29

Native learning: TinyTransformer becomes trainable. Tag: `v0.3.0-native-learning`.

## v0.2 — 2026-11-29

True model, built in Candle rather than selected from a pretrained checkpoint. Tag: `v0.2.0-true-model`.

## v0.1 — 2026-11-29

Original scope lock: budget-aware gate, two specialists, and domain-brain stubs. Tag: `v0.1.0-scope-lock`.
