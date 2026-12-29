# Maslow

[![CI](https://github.com/thatREAguy/Maslow/actions/workflows/ci.yml/badge.svg)](https://github.com/thatREAguy/Maslow/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-1.85%2B-orange.svg)](https://www.rust-lang.org/)

## What Maslow is

Maslow is a small research model written in Rust with Hugging Face Candle. It pairs a transformer that reads a sentence into five typed fields with a grammar and fact ledger that retain, recall and refuse. The transformer in the seated file has 70,235 parameters and a 32-byte window. An experimental copy may grow past that count. The seated file is not resized until a log meets the phase 2 checks.

The design bet is that reading new wording may need the network, while answering from knowledge already retained should not: recall from the ledger runs no forward pass. On the training machine, `seated` now opens a 70,235-parameter file ahead of a 122,011-parameter file written beside the locked checkpoint. On the clause and stem path that larger file scored 20/20 on the twenty route paraphrases, with 0 false assertions and a ledger-recall median of 1,909 ns per ask (`SCOPE_v0.10.110.md`). The closed-head score on those same twenty is still 1/20 (`SCOPE_v0.10.28.md`, `SCOPE_v0.10.108.md`). The untouched count with no rule added is 16/22, not 17/22. The 17/22 is that set after a predicate swap. A later set of new nouns inside those same frames scored 20/20 exact, and nothing was stored (`SCOPE_v0.10.112.md`). That set did not include a construction the path did not already handle. One emitted fact, `chert is gray`, then became `consistent` after two different documents, and one contradiction blocked it. The other rows were not admitted (`SCOPE_v0.10.113.md`). The locked file scored 15/20 on the same twenty paraphrases. All five misses lose a gold word the 32-byte window does not contain whole (`SCOPE_v0.10.114.md`). On eight short sentences the parser cannot read, the locked reader's own fields matched 0/8. The mean outcome word matched 8/8 and the mean entity matched 0/8 (`SCOPE_v0.10.115.md`). The same relation field then scored 2/8, below always predicting `is` at 4/8, and negation scored 0/4 (`SCOPE_v0.10.116.md`). Both own readings then matched 0/8, so nothing was admitted (`SCOPE_v0.10.117.md`). At that measurement `route` opened the 122,011-parameter route file. The locked reader was scored separately and matched 0/8. They are not the same reader (`SCOPE_v0.10.118.md`). A new 70,235-parameter reader then matched 6/8 on its mean reading and 4/8 on its sum reading. Its relation field was 7/8. Nothing was admitted (`SCOPE_v0.10.119.md`). A heavier operation cue then left the mean at 6/8 and moved the sum to 6/8. `kelp` abstained, and `puck` still put `not` in the outcome slot (`SCOPE_v0.10.120.md`). Six of those rows were then retained, and one contradiction blocked each of them. `kelp` and `puck` were not retained (`SCOPE_v0.10.121.md`). A decoder margin then scored 5/8 on each reading. `kelp` and `puck` stayed open, and `wren` dropped `not` on the mean (`SCOPE_v0.10.122.md`). An operation-only margin then matched 6/8 and 6/8 on that set and 5/8 and 6/8 on a second suite. Nothing was installed (`SCOPE_v0.10.123.md`). The outcome margin alone then scored 5/8 and 5/8. Both margins scored 6/8 and 6/8. Fresh mean was 3/8 and fresh sum was 4/8 on both. Nothing was installed (`SCOPE_v0.10.124.md`). A polarity-paired lesson then kept 800 positive and 800 negative rows. Seed 0 was reserved 7/8 and 5/8. One later paired seed reached 7/8 and 7/8 and did not repeat (`SCOPE_v0.10.125.md`). Splitting the extra cue weight then scored a new suite at 6/8 and 6/8, against 4/8 and 4/8 for the same-order slot control. The original eight, which were not the gate, scored 8/8 and 8/8. Nothing was installed (`SCOPE_v0.10.126.md`). The next measurement crossed those two changes on 64 new sentences. Seed 0 was 43/64 for the slot loss and 55/64 for the even loss. Pairing then raised the slot scores and lowered the even scores. The best sum was 55/64. Nothing was installed (`SCOPE_v0.10.127.md`). More steps did not close the suites. The best 800-step reading was 57/64 and 55/64, and the sealed holdout on that trajectory fell from 28/32 to 18/32 (`SCOPE_v0.10.128.md`). The operation row was then scored as one word (`SCOPE_v0.10.129.md`). On the training machine the original eight were 4/8 and 4/8. The four affirmative rows matched, including `kelp`. The four negative rows missed: three put the operation on `is`, and `puck` put the outcome on `not`. The 64-sentence suite was 53/64 and 53/64. The sealed pairs were 17/32 and 17/32. Nothing was installed (`SCOPE_v0.10.129.md`). The same two losses were then each read by both decoders (`SCOPE_v0.10.130.md`). On the word-trained file, the byte decoder read the original eight as 6/8 where the word decoder read 4/8. The highest wide reading was 58/64 and 59/64. Nothing was installed (`SCOPE_v0.10.130.md`). The next command keeps that slot loss and byte decoder, and compares the existing lesson with a larger matched-pair lexicon on 32 new sealed pairs (`SCOPE_v0.10.131.md`). The diverse lesson read 64/64 and 64/64 on all three order seeds. The existing lesson did not. Thirty-two affirmative readings were admitted and then blocked. `seated` now opens that 70,235-parameter file ahead of the 122,011-parameter route file. The locked checkpoint was not overwritten. The four frozen step-4 rows stay failed. The parameter count stays 70,235. The locked checkpoint was not overwritten. `seated` opens the diverse file ahead of the 122,011-parameter route file. `walk` (`SCOPE_v0.10.132.md`) ran and did not train that file. `quoll is gray at voel` decoded `quoll|voel|is|gray`. `quoll` and `voel` were new. `gray` was not. One neural proposal was admitted. One parsed file made it `consistent`. A copy did not count. The reload took 0 forwards and reconstructed the sentence with the reader closed. One contradiction emptied the next recall. `route` on that same seated file scored the original twenty at 0/20, with structural semantic 60/60, structural forwards 0, and false assertions 0. That is not the 64/64 spread score and not the 20/20 clause-and-stem score. The weights are published under Apache-2.0 in [`weights/`](weights/).

### The model, part by part

| Part | What the code does | Where |
|---|---|---|
| Reader (neural) | A from-scratch transformer over bytes (vocabulary 256, width 64, 4 heads, one attention block and one feed-forward block of width 256, maximum 32 bytes). It has no language-model head. Five classification heads output the operation (assert, query, negate), entity, relation, context and value, and five 64-dimensional role vectors point at the input words. 69,915 parameters plus 320 role-vector parameters is 70,235. | `src/typed.rs` (`TypedTransformer`, `LocalModel`) |
| Reader training | `maslow local` trains four seeds for at most 2,000 steps each (patience 200) with AdamW at learning rate 1e-3 and batch size 8. The loss is the five field losses plus a pointer loss at weight 0.50. The data is template-generated, labelled sentences over five entities (sky, grass, snow, coal, sun), four contexts and eight colors. The checkpoint with the best validation score is kept. | `src/fields.rs` (`run_local`, `train_seed`) |
| Byte-level `TinyTransformer` | The earlier specialist: the same body with a next-byte head, 84,800 parameters. The gate trains it for 960 steps on 14 fixed sentences. In `maslow serve` with no argument its output is recorded and never spoken as an answer. | `src/specialists/language.rs`, `src/gate.rs` |
| Binder and grammar (symbolic) | Fixed word frames and a template grammar with a closed lexicon (5 entities, 4 contexts, 8 colors) turn a sentence into the same five-field record, with no weights loaded. | `src/reader.rs` (`bind`, `ordinary`), `src/fields.rs` (`rust_parse`) |
| Gate | Bookkeeping inside the process. It holds an inference budget in credits (a checkpoint load costs 2,000 and one forward 1,000), a learning-step budget and a core reserve, and it moves a specialist through dormant, loading, active and unloading. The reader is authorized before any checkpoint byte is read and is released after the forward. The planning specialist is a stub that returns a placeholder string. | `src/gate.rs`, `src/specialists/planning.rs` |
| Ledgers (symbolic) | Three JSON stores on disk. The color ledger `maslow_v095_facts.json` (`src/verify.rs`) backs `verify`, `recall` and `serve`. The session ledger (`src/foundation.rs`, `Session`) holds records of entity, context, relation, outcome, standing, sources and retractions, with in-memory `BTreeMap` indexes, and backs `route`, `scale`, `hops` and most later commands. The actions ledger `maslow_v097_acts.json` (`src/acts.rs`) answers "what does the X do". | see the files |
| Commands | `src/main.rs` dispatches about 200 subcommands, mostly locked experiment protocols. The no-argument usage text has 62 lines, which cover only part of that set. `route`, `hops`, `diverse`, `consolidate`, `fieldscore` and `expose` are not in that list. | `src/main.rs` |

### How input flows

This is the `maslow serve` path (`src/serve.rs`, `src/learn.rs`). The v0.10.28 `maslow route` interface (`src/route.rs`) differs in that it asks the session ledger (`Session::ask`) first and opens the reader once, only if the grammar has nothing to say and the budget allows.

```
 input sentence
      |
      v
 action question? ("what does the sun do at night")  -> actions ledger
      |
      v
 binder + grammar: bind, ordinary, rust_parse        no weights loaded
      |                                  |
      | recognized                       | not recognized
      |                                  v
      |                       refuse if longer than 32 bytes ("truncated")
      |                       gate: refuse if the budget cannot cover load + forward ("budget")
      |                       refuse if no committed reader checkpoint exists ("unresolved")
      |                                  |
      |                                  v
      |                       reader: one forward, then released     src/typed.rs
      |                       a reading that is an assertion with the word "appears"
      |                       and whose words support its fields may be entered;
      |                       everything else is refused
      |                                  |
      v                                  v
 color ledger                            src/reconstruct.rs (admit_ids), src/verify.rs
   assert  -> entered (new key) or kept/refused (existing key)
   query   -> look up the standing of the key
   negate  -> REFUSE not a query
      |
      v
 consistent   -> answer with provenance (seeded or entered)
 otherwise    -> REFUSE <status>  (contradicted, unverified, invalid, absent, unspoken)
```

The gate sits on the reader, not in front of the whole path. A recognized sentence reaches the ledger without opening it (structural forwards were 0 in the v0.10.28 run).

Two routes exist from reader to ledger, and they differ. In the `serve`/`learn` path above, an assertion the reader reads may be entered as a `consistent` fact with provenance `entered` if it passes `supported_assertion` in `src/learn.rs`: it must contain the word `appears` and the sentence must contain the entity, context and color words the reading names. In the v0.10.x session ledger, a reading admitted with `Session::admit_neural` is recorded as `unverified` with source `neural`, is not spoken, and becomes `consistent` only with a file witness or an `agreed` source (`judge_claims` in `src/foundation.rs`).

### Ledger states

For the color ledger (`src/verify.rs`, `src/reconstruct.rs`):

| State | What the ledger holds | What a query gets |
|---|---|---|
| `consistent` | Retained value with at least one piece of evidence, all of it agreeing | The value, with provenance (`seeded` or `entered`) |
| `contradicted` | Evidence for two different values | `REFUSE`; neither value is returned |
| `unverified` | A retained value with no evidence | `REFUSE` |
| `invalid` | A retained fact later marked invalid (`verify invalidate`) | `REFUSE` |
| `absent` | No record for the key | `REFUSE` |
| `unspoken` | A consistent fact the grammar has no sentence for | `REFUSE` |

`recall` prints `MISS` for any refused key. The session ledger uses `consistent`, `contradicted`, `unverified` and `retracted`, and its answers are `recognized`, `reconstructed`, `qualified`, `missing` and `refused`.

The example run under [Quick start](#quick-start) shows one key in each of four of these states. These are measured behaviors on closed test sets. They do not say the retained values are true, and they do not cover cases the tests do not contain. Limits that the code shows:

- The evidence `verify` checks against is a fixed list of eight sentences in `src/verify.rs`.
- An `entered` fact is marked `consistent` when it is written and is skipped by later evidence checks. For example, `serve "snow holds black night"` on the example table is entered, even though that evidence list contains "night snow is white".
- `ROADMAP_LOCK.md` records that one live witness can leave a standing `consistent`, and that one contradicting witness does not yet block a license at the live threshold.

### How to read the 1/20 result

The 1/20 is a failed reader result, and the repository reports it as one. Three things are also recorded about it.

- The 19 misses were not stored and not asserted (`SCOPE_v0.10.28.md`). The route run withholds every neural reading, the matching one included, so those 19 are not cases where the model judged a parse uncertain and declined.
- Reader confidence is not a usable gate. In the v0.10.29 field-score run the one exact reading (`the day sky is not gray`) had confidence 0.728 and was withheld by the 0.90 rule, while the four readings admitted at 0.968 to 0.997 confidence were all wrong, each with the wrong context word (`SCOPE_v0.10.29.md`). An admitted reading stays `unverified` and is not spoken, so in that path it is the ledger rule, and not the reader, that keeps those errors from becoming answers.
- A later run notes that zero false admissions there is "the threshold withholding every reading, not a proof that the confident readings are the correct ones" (`SCOPE_v0.10.31.md`).

What the result shows is that the reader, as trained, does not reliably map unseen wording to the expected fields, and that none of the misses reached the ledger as an assertion. Whether the cause is capacity, training, or something else has not been tested; see [BENCHMARKS.md](BENCHMARKS.md#open-tests).

### For researchers, grant reviewers and contributors

**Researchers.** The question under test is whether a small reader can sit in front of a symbolic ledger, with its reading treated as a proposal that is checked before anything is answered and with recall costing no forward pass. Measured so far, on closed sets: structural inputs open the reader 0 times, routing was 100/100 on a pre-written 100-input set, and false assertions were 0 on that set (`SCOPE_v0.10.28.md`). The locked route's closed-head paraphrases are 1/20. The route file written in v0.10.110 scores the clause and stem path at 20/20 on those twenty, with 0 false assertions and a ledger-recall median of 1,909 ns per ask. The untouched count is 16/22. The 17/22 is a rescore, not a new held-out. That file scored 29/29 on an inspected 30-sentence suite after programmed frames (`SCOPE_v0.10.102.md`). The same file, with no new rule, scored 15/21 on sentences that suite did not contain (`SCOPE_v0.10.103.md`). A later untouched set, also with no new rule, scored 16/22, and all ten of its copulas matched (`SCOPE_v0.10.105.md`). Four ledger rules rescored the first untouched set at 21/21 (`SCOPE_v0.10.104.md`). That rescore is not a new held-out. The promotion gate held three of four lines and did not write the checkpoint (`SCOPE_v0.10.106.md`). The side file then scored 1/20 on the route's closed heads, the same count as the locked route (`SCOPE_v0.10.108.md`). The clause and stem path then scored 20/20 on those same twenty sentences. The recall median on single asks was 2,000 ns, and that file was not written (`SCOPE_v0.10.109.md`). A later run timed 100 asks per sample. The median was 1,909 ns per ask. The training machine wrote `maslow_v01110_route.safetensors`, and `maslow route` opens it. The locked file was not overwritten (`SCOPE_v0.10.110.md`). Every result, including the failures, has a `SCOPE_v*.md` file. [BENCHMARKS.md](BENCHMARKS.md) lists them with status and hardware.

**Grant reviewers.** This is feasibility-stage work on a CPU-only Rust codebase (Candle, no GPU feature enabled). The grammar, ledger, refusal and routing mechanics are measured on closed synthetic sets. The locked reader's closed-head score on unseen paraphrases is 1/20. A 122,011-parameter file scored those twenty at 20/20 on the clause and stem path, with 0 false assertions and a ledger-recall median of 1,909 ns per ask (`SCOPE_v0.10.110.md`). `seated` now opens a 70,235-parameter file ahead of it, and `route` on that file scored the same twenty at 0/20 (`SCOPE_v0.10.132.md`). The 20/20 is not the closed-head score. The untouched count is 16/22. The 17/22 figure is the same sentences after a predicate swap. A side file, now that route file, scored 29/29 exact on an inspected 30-sentence suite, with a 20/20 ledger control on the original twenty, in 2,054,483 microseconds of CPU training (`SCOPE_v0.10.102.md`). Those sentences were read while the frames were written. The same file then scored 15/21 on 21 sentences that suite did not contain, with no new rule (`SCOPE_v0.10.103.md`). Four ledger rules then scored those same sentences at 21/21 (`SCOPE_v0.10.104.md`). That rescore is not a new held-out. A later untouched set scored 16/22 with no new rule (`SCOPE_v0.10.105.md`). The promotion gate held three of four lines. The recall median was 2000 ns, and the line requires under 2000 ns. A later warm batch of 1,000 asks had a median of 1,900 ns, and the same 22 sentences scored 17/22 after a predicate swap (`SCOPE_v0.10.107.md`). That rescore is not a new held-out. The checkpoint was not written (`SCOPE_v0.10.106.md`). The same side file then scored 1/20 on the route's closed heads (`SCOPE_v0.10.108.md`). The clause and stem path scored those twenty sentences at 20/20. The recall median on single asks was 2,000 ns, and that file was not written (`SCOPE_v0.10.109.md`). A later run timed 100 asks per sample. The median was 1,909 ns per ask. The training machine wrote `maslow_v01110_route.safetensors`, and `maslow route` opens it. The locked file was not overwritten. The weights are published under Apache-2.0 in [`weights/`](weights/). The hardware used is recorded where the repository records it, and not otherwise; see [BENCHMARKS.md](BENCHMARKS.md#hardware). The v0.10.1 deployment targets are references, not achieved results.

**Contributors.** Documentation and test pull requests are welcome. Reader and weight changes are not ([CONTRIBUTING.md](CONTRIBUTING.md)). The weights are published under Apache-2.0 in [`weights/`](weights/). The most useful input is a specific experiment or a reproduction. The locked file is still v0.9.4.7. `seated` now opens `maslow_v01119_own.safetensors` when that file is present: the diverse seed-0 reader, 70,235 parameters, byte decoder (`SCOPE_v0.10.131.md`). The 122,011-parameter route file remains on disk and is opened only if the own file is absent. The other training commands still start from v0.9.4.7. It scored 15/21 on sentences the inspected suite did not contain. Four ledger rules then scored those same sentences at 21/21. That rescore is not a new held-out. A later untouched set scored 16/22. A predicate swap then scored those same sentences at 17/22. That rescore is not a new held-out. The side file then scored 1/20 on the route's closed heads. The clause and stem path scored 20/20. The recall median on single asks was 2,000 ns, and that file was not written (`SCOPE_v0.10.109.md`). A later run timed 100 asks per sample. The median was 1,909 ns per ask. The training machine wrote `maslow_v01110_route.safetensors`, and `maslow route` opens it. The locked file was not overwritten (`SCOPE_v0.10.110.md`). [BENCHMARKS.md](BENCHMARKS.md#open-tests) lists the tests that are locked and not yet run. Use [Issues and Discussions](https://github.com/thatREAguy/Maslow/discussions) for results or proposals.

## Executive summary

Maslow is an experimental hybrid artificial intelligence architecture designed to fundamentally reduce the computational cost of acquiring, retaining and applying knowledge.

Unlike traditional large language models, which primarily encode knowledge within neural weights and repeatedly activate neural networks to process information, Maslow separates knowledge retention from neural inference.

Its neural system is selectively activated when unfamiliar information requires interpretation. Validated knowledge and learned patterns are then retained structurally, allowing future reconstruction without repeating the original neural computation.

Answers come from a fact ledger. A stored fact is marked `consistent`, `contradicted`, `unverified`, or `invalid`. A missing key is `absent`. When evidence conflicts, the fact is `contradicted` and the query is refused rather than answered with one of the values. A neural reading is a proposal. It does not become an answer until the ledger marks it `consistent`.

### Current results

These measurements are not interchangeable. The first is the locked route's paraphrase check. The second is a side file on a suite that was inspected while the frames were written. The third is that side file on sentences the suite did not contain, with no new rule. The fourth is those same sentences after four ledger rules, and it is not a new held-out. The fifth is a later untouched set, also with no new rule. The sixth is those same sentences after a predicate swap, and it is not a new held-out. The seventh is a structural fill of equivalent sentences from derived frames.

- **1/20** unseen paraphrase semantic score, from a live `maslow route` run recorded in v0.10.28. The run used 100 mixed inputs, including 20 unseen semantic paraphrases. Each paraphrase was scored against expected fields that were written before the sentence was parsed. One of those 20 matched the expected fields. The other 19 were not stored and were not asserted. The matching sentence was not printed, so the run does not identify which sentence matched. One correct mapping is not paraphrase comprehension. On the same run, routing was 100/100, structural semantic was 60/60, and false assertions were 0. The 122,011-parameter side file later scored 1/20 on the same closed-head scorer (`SCOPE_v0.10.108.md`). It did not beat this line. The clause and stem path scored 20/20 on these twenty sentences (`SCOPE_v0.10.109.md`). That is not this closed-head score. The recall median on single asks was 2,000 ns, and that file was not written. A later run measured 1,909 ns per ask and wrote `maslow_v01110_route.safetensors`. `maslow route` opens that file. The locked file was not overwritten (`SCOPE_v0.10.110.md`). Nothing was stored in this repository.
- **29/29** exact on the 30-sentence stress suite, from `lemma` in v0.10.102. The side file has 122,011 parameters and is not in service. The original twenty stayed at a ledger pointer of 20/20. Nine copula sentences stayed exact. The second fact was 3/4. Training was 80 steps and 2,054,483 microseconds on CPU. The suite was inspected while the frames were written. This is not the 1/20 route score, and nothing was promoted.
- **15/21** exact on 21 sentences that were not in that suite, from `hold` in v0.10.103. No rule was added. The inspected thirty stayed at 29/29. The second fact was 1/3. The reject row held. Training was 80 steps and 1,944,511 microseconds. This is not the 1/20 route score, and nothing was promoted.
- **21/21** on those same 21 sentences after four ledger rules, from `stem` in v0.10.104. The second fact was 3/3. The reject row held. The inspected thirty stayed at 29/29. Training was 80 steps and 1,891,349 microseconds. This is not a new held-out. The 15/21 remains the count with no rule added. Nothing was promoted.
- **16/22** exact on 22 sentences that were not in the hold suite, from `fresh` in v0.10.105. No rule was added. All ten copulas matched, including `pink` and `tan`. The second fact was 1/4. The reject row held. The inspected thirty stayed at 29/29. Training was 80 steps and 1,914,155 microseconds. This is not the 1/20 route score, and nothing was promoted.
- **17/22** on those same 22 sentences after the predicate swap, from `fit` in v0.10.107. The second fact was 2/4. The reject row held. The inspected thirty stayed at 29/29. The warm median of 1,000 asks was 1,900 ns. This is not a new held-out. The 16/22 remains the count with no rule added. Nothing was promoted.
- **40/40** equivalent sentences filled as structural, from `maslow consolidate` in v0.10.31. Eight frames were derived from 100 corrected exposures. The names were already registered. No reconstructed assertion was stored in the ledger. The reused labels included 55 corrections supplied by the harness, not discovered by the reader. This is not a new grammatical discovery, and it is not the same measurement as the 1/20 score above.
- **10,000+** structural fact records tested
- **1.5 µs** median structural recall latency
- **0** additional neural parameters required for corrective retention and structural generalization

The 1/20, the 40/40, the 10,000 records, and the 1.5 µs median were measured on a consumer-grade Lenovo IdeaPad Slim 3 (15AMN8, model 82XQ) with approximately 6 GB of RAM (5.8 GB usable). The 29/29, the 15/21, the 21/21, the 16/22, and the 17/22 were measured on the training machine. Its specification is not recorded in the repository. The scope-file sources for each figure, the conditions, and the results that failed are collected in [BENCHMARKS.md](BENCHMARKS.md).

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

The v0.10.102 side file scored 29/29 on the inspected stress suite. That score uses programmed frames: a color word cannot be the entity, a color stem is the ledger word, and a one-clause relative does not keep an interior context. `though white by day` still does not emit its second fact. The locked reader was not replaced.

Source: Maslow v0.10.166 ([https://github.com/thatREAguy/Maslow](https://github.com/thatREAguy/Maslow)), alongside reported experimental results. `close4` ran. All four phases closed on the seated file. Both hashes held, and they differ. `step 4 closed true.` This is not a 99.4% result. This is not autonomous learning. Four already-read sentences were corroborated, served with the reader closed, and emptied by one opposing document. Fields closed. This is not a new generalization. INT4 was not run. Step 4 stays open. `three` ran and did not train. `what is mara at saltflat` was `refused` with the reader closed. A second forward of the same sentence was not admitted. Phase 3 closed. This is not a new generalization. The four consistent field cycles were not run by that command. Step 4 stays open. `two` ran and did not train. The matching gray document did not restore `mara|saltflat|is|gray` after `blue`. Phase 2 closed. This is not a new generalization. Phase 3 was not run. Step 4 stays open. `one` ran and did not train. `mara is gray at saltflat` was read as `mara|saltflat|is|gray` on both poolings. The live mean was admitted. `blue` left it `contradicted`. A copy did not count. The agreeing file was not sent. Phase 1 closed. Phase 2 was not run. Step 4 stays open. `rows` ran and did not train. The mass regression held. On 24 new sentences the operation word was `is` or `not` on 22 of 24 sums and 23 of 24 means. `indri` stayed on orange. `loris` was yellow on the sum and `is` on the mean. Four new negatives kept `not`. That does not clear the recorded lost negations. No sentence was selected. `mass` ran and did not train. The read printed PASS. The parent then looked for a line the read does not print, so reload was not run. Hue's miss was not rewritten. On 16 new pairs the operation word was `is` on 11 of 16 sums and 14 of 16 means, and `not` on 13 of 16 of each. The color won 1 of 32. No sentence was selected. `hue` ran and did not train. `addax is white at coulee` was read as `addax|coulee||white` on both poolings. The operation word was `white`, so the relation was empty. Nothing was admitted. The color clash was not applied. That is a miss, not a blocked color. The agreeing file was not sent. `serve` was not called. `spread` ran on the training machine. The diverse lesson read 32 new polarity pairs as 64 of 64 and 64 of 64 on three order seeds. The existing lesson read 39/64 and 40/64, 47/64 and 48/64, and 44/64 and 44/64. Thirty-two affirmative readings were admitted. The negative reading was not stored. One contradiction blocked each of the 32. `seated` opens the diverse seed-0 file, 70,235 parameters, ahead of the 122,011-parameter route file. `walk` ran and did not train. `quoll is gray at voel` decoded `quoll|voel|is|gray`. `quoll` and `voel` were new. `gray` was not. One neural proposal was admitted. One parsed file made it `consistent`. A copy did not count. The reload took 0 forwards and reconstructed the sentence with the reader closed. One contradiction emptied the next recall. `batch` then scored eight sealed sentences at 7 of 8 on that frozen file. `okapi is not black at butte` was read as `okapi|at|is not|black` and was not stored. Two unsupported proposals stayed unanswered. Five duplicates did not add a witness. Five facts survived a restart, and three were then contradicted. That rejection of `okapi` in `batch` used the answer. `plain` then admitted all 8 decoded tuples. Exact was 7 of 8 and was not the gate. `okapi|at|is not|black` stayed `unverified` because the file says `butte`. Five agreeing files survived a restart, and three were then contradicted. `route` on the seated file scored the original twenty at 0/20, with structural semantic 60/60, structural forwards 0, and false assertions 0. That is not the 64/64 spread score and not the 20/20 clause-and-stem score. The locked checkpoint was not overwritten. The four frozen step-4 rows stay failed. The untouched count on the earlier set stays 16 of 22. The closed-head score on the route paraphrases stays 1 of 20. The weights are published under Apache-2.0 in [`weights/`](weights/).

Maslow is a public research project in Rust: a neuro-symbolic architecture implemented with Hugging Face Candle. A small language model interprets unfamiliar wording, and validated knowledge is retained in a structural fact ledger so later recall does not re-run the network. New facts can be entered and retrieved without fine-tuning the reader, which is continual learning without retraining, and that is how the project aims to reduce inference cost once knowledge has been checked. The implemented networks run on CPU, and the current-results figures were measured on consumer hardware with low RAM. When evidence conflicts or a fact is missing, Maslow refuses instead of guessing. Weights are trained from scratch in this repository; they are not derived from a pretrained model. The code is licensed under the [Apache License, Version 2.0](LICENSE). The weights are published under the same license in [`weights/`](weights/). Language training is in progress.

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

The locked research tip is **v0.10.271**. An experimental copy may grow past 70,235 parameters. The seated file is not resized by that permission. PEAK stays seated. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.271.md`. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.217.md`. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.216.md`. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.215.md`. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.214.md`. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.213.md`. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.212.md`. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.210.md`. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.209.md`. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.208.md`. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.207.md`. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.206.md`. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.205.md`. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.204.md`. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.203.md`. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.202.md`. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.201.md`. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.200.md`. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.199.md`. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.198.md`. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.197.md`. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.196.md`. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.195.md`. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.194.md`. `frame` ran on the training machine. That log is the record. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.193.md`. `noun` ran on the training machine. That log is the record. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.192.md`. `skip` ran on the training machine. That log is the record. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.191.md`. `part` ran on the training machine. That log is the record. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.190.md`. `stay` ran on the training machine. Context stayed on `is`. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.189.md`. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.181.md`. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.180.md`. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.179.md`. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.178.md`. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.177.md`. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.176.md`. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.175.md`. The three side readings were not installed into the decoder. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.174.md`. A wider fronted lexicon did not keep the eight and did not lift the withheld sentence. Nothing was installed. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.173.md`. The withheld sentence moved and missed both readings. Nothing was installed. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.172.md`. Documents without a span target did not move the withheld miss. Scale was not run. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.171.md`. Inside 32 bytes the second area matched 14 of 14 and did not assert them. Six sentences past the window opened neither reader. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.170.md`. `serve` scored the twenty at 0 of 20 and did not open either neural file. Structural forwards stayed 0. A contradicted claim stayed refused. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.169.md`. `route` does not open the second area. Structural forwards stayed 0. Unknowns were not asserted. One second-area tuple still followed the document rules. `together false.` See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.168.md`. Structural queries were 60 of 60 with forwards 0. The seated file was 0 of 20. A miss then opened the clause-and-stem file, which hit 20 of 20. That is the existing path, not a new result. The paraphrase benchmark stays open. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.167.md`. `block` ran. The copy was not installed. Mean full 4 of 8. Sum full 3 of 8. Phase 1 is not closed. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.147.md`. `eight` ran and did not train. Phase 1 matched 3 of 8 on both poolings and is not closed. Step 4 is not closed. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.146.md`. Step 4 closes only when four phases close on the `bare` eight: both poolings match, both relation counts beat always-`is`, two non-copy documents retain a matched reading, and that reader is the reader in service. None of those phases is closed. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.145.md`. The closed protocols are contradiction, later agreement, production refusal, and four corroborated field cycles. Four live means were served with forwards 0 and emptied by one opposing document. Fields are closed. This is not a new generalization. Step 4 is not closed. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.143.md`. `three` ran and did not train. The production route refused the contradicted mean. Serve forwards were 0. The second forward was not admitted. Phase 3 is closed. The four consistent field cycles were not run by that command. Step 4 is not closed. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.142.md`. `two` ran and did not train. The matching gray document did not restore the contradicted mean. Phase 2 is closed. Phase 3 was not run. Step 4 is not closed. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.141.md`. `one` ran and did not train. The live mean `mara|saltflat|is|gray` was admitted. `blue` left it `contradicted`. Phase 1 is closed. The agreeing file was not sent. Phase 2 was not run. Step 4 is not closed. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.140.md`. `rows` ran and did not train. The mass regression held. On 24 new sentences the operation word was `is` or `not` on 22 of 24 sums and 23 of 24 means. `indri` stayed on orange. Moving `gray` later did not move the operation word. Four new negatives kept `not`, and the recorded lost negations still stand. No sentence was selected. Phase 1 was still open. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.139.md`. `mass` ran and did not train. Hue stayed `addax|coulee||white`, operation word `white`. Seen affirmative operation was `is` on 6 of 7 sums and 7 of 7 means. Seen negative operation was `not` on 4 of 4. On 16 new pairs, operation `is` was 11 of 16 sums and 14 of 16 means, and operation `not` was 13 of 16 on both. The color won once and the mean did not overturn it. No sentence was selected. The read printed PASS. The parent rejected its own wording and did not reload. See [CHANGELOG.md](CHANGELOG.md) and `SCOPE_v0.10.138.md`. `hue` ran: `addax is white at coulee` was read as `addax|coulee||white` on both sum and mean. The operation word was `white`. The relation was empty. Admitted 0. The color clash was not applied. That is a miss, not a blocked color. That run did not close phase 1. Phases 2 and 3 were not run. The last `route` score is still `stand`: the twenty stayed 0 of 20. `mass` does not score those twenty. Step 4 is not closed. The parameter count stays 70,235. The closed-head score on the route paraphrases stays 1/20.

Language training is in progress. The five published weight files are committed in `weights/`. Runtime experience and structure files are not committed.

## What this is not

- Not a product and not a hosted API.
- Not an open-domain language model.
- Not a 99.4% claim. That figure appears in the scope files as a research target for size reduction (about 167×), not as a measured result.

## Open weights

Weights are trained from scratch in this repository, on corpora written for Maslow (a small, closed set of color and sky sentences and related templates). Five weight files are published under Apache-2.0 in [`weights/`](weights/), alongside the code.

| File | Parameters | Role | SHA-256 |
|---|---|---|---|
| `weights/maslow_v01119_own.safetensors` | 70,235 | Installed reader | `5df7e6bcf86098bc189eaaf6be5698e74af125f32d1f492b683652c86e728475` |
| `weights/maslow_v01166_seated.safetensors` | 70,235 | Seated reader from the bare-eight close. Not the older installed file. | `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30` |
| `weights/maslow_v0947_00910001_val.safetensors` | 70,235 | Locked checkpoint | `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942` |
| `weights/maslow_v01110_route.safetensors` | 122,011 | Route file | `306635289adfa508ccbfda0880c3575f498aa6113d18264572c6b13ea71abfe6` |
| `weights/maslow_language.safetensors` | 84,800 | Language file, not the seated reader | `bbbed53d986ac2474ee8ca257cd0f3eac38c484d6f1babb147683fb28cba94a2` |

See [WEIGHTS.md](WEIGHTS.md) and [MODEL_CARD.md](MODEL_CARD.md).

## Roadmap

The weights are published under Apache-2.0 in [`weights/`](weights/). Language training is in progress. The locked experiment record is the `SCOPE_v*.md` files. [NEXT_PHASE.md](NEXT_PHASE.md) is an earlier planning note; it is not a schedule.


## Versioning

The Cargo package version is `0.1.0` (`Cargo.toml`). Research milestone versions, such as v0.10.85, are recorded in the `SCOPE_v*.md` files and in [CHANGELOG.md](CHANGELOG.md). Those two series are independent; a research lock does not bump the crate version.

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

Feedback, issues, and [Discussions](https://github.com/thatREAguy/Maslow/discussions) are welcome. Documentation and test pull requests are welcome. Reader and weight changes are not; see [CONTRIBUTING.md](CONTRIBUTING.md).

## Contributors

Maslow was designed and trained by Elijah Godsil ([@thatREAguy](https://github.com/thatREAguy)). Grok Bot assisted with documentation and review; see [CONTRIBUTORS.md](CONTRIBUTORS.md).

## License

Copyright 2026 Elijah Godsil. Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

To report a vulnerability, see [SECURITY.md](SECURITY.md).
