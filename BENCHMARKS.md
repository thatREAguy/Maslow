# Benchmarks and results sheet

A single reference for what Maslow has measured, on what, with which command, and with what status. It consolidates figures that are recorded in the `SCOPE_v*.md` files, [CHANGELOG.md](CHANGELOG.md), [README.md](README.md) and [ROADMAP_LOCK.md](ROADMAP_LOCK.md). It adds no new measurements. Where a figure is not recorded in the repository, this sheet says so.

Written against research tip **v0.10.103**. The rows through v0.10.71 are unchanged. Counts below, such as the number of scope files, will drift as new locks land.

Nothing here is promoted: v0.9.4.7 (70,235 parameters, 32-byte window) is still the sole leading reader. None of these results is autonomous learning. The 99.4% figure in the scope files is a size-reduction target, not a measured result.

## Contents

- [Hardware](#hardware)
- [Reproduction](#reproduction)
- [Metric definitions](#metric-definitions)
- [Measured results](#measured-results)
- [Failures and negative results](#failures-and-negative-results)
- [Not run, not started, or not achieved](#not-run-not-started-or-not-achieved)
- [Open tests](#open-tests)

## Hardware

The repository records hardware in two forms.

| Applies to | Hardware recorded | Source |
|---|---|---|
| The "Current results" figures in the README (1/20 paraphrase, 40/40 structural fill, 10,000+ records, 1.5 µs median recall, 0 added parameters) | Lenovo IdeaPad Slim 3 (15AMN8, model 82XQ), approximately 6 GB RAM (5.8 GB usable) | `README.md`, "Current results" and "Quick start" |
| Most locks from v0.10.31 onward, marked "measured on the training machine" or "run on the training machine" | Not recorded. The specification of the training machine does not appear in the repository. | `SCOPE_v0.10.31.md` and later |
| Process memory in the v0.10.31 `vocab` run | Peak RSS 27,631,616 bytes (process high-water mark). This is a memory figure, not a machine specification. | `SCOPE_v0.10.31.md`, line 328 |

The individual SCOPE files for v0.10.28 and v0.10.31 do not repeat the IdeaPad specification. The README attributes the headline figures to it. Treat that attribution as the README's statement, not as something each scope file independently records.

Compute: the code uses the Candle CPU device, and `Cargo.toml` enables no GPU feature. The networks run in FP32. Quantization is a possible future step and has not been done.

The v0.10.1 deployment targets (a laptop plus about 1.5 TB of INT4 storage, a phone plus 8 GB USB) are references in `SCOPE_v0.10.1.md`. They are not achieved results.

## Reproduction

Rust 1.85 or later (`rust-version` in `Cargo.toml`, tested in CI on stable Linux, stable Windows and Rust 1.85 Linux).

| Goal | Command | Needs |
|---|---|---|
| Run the test suite | `cargo test --release --locked -- --test-threads=1` | Nothing extra. This is the CI command. |
| Ledger states, no weights | `cp examples/maslow_v0947_structures.json .` then `cargo run --release -- verify` | The example ledger table in `examples/` |
| Recall and serve from that ledger | `cargo run --release -- recall "day grass color?"`, `cargo run --release -- serve "coal holds black night"` | The ledger written by `verify` |
| Foundation harness (v0.10.2) and diversity check (v0.10.26) | `cargo run --release -- foundation`, `cargo run --release -- diverse` | Both ran to `PASS` in a clean directory holding only the example table, with no checkpoint present |
| Train the in-service reader | `cargo run --release -- local` | Writes `maslow_v0947_*.safetensors` in the current directory |
| Hops (v0.10.27), scale (v0.10.21 to v0.10.25), route (v0.10.28) | `cargo run --release -- hops`, `scale`, `route` | A trained checkpoint from `local`. Without one they stop with "no local checkpoint". |
| Field scores (v0.10.29, v0.10.30) | `cargo run --release -- fieldscore` | A trained checkpoint |
| Candidate suites (v0.10.31) | `exposure`, `window`, `capacity`, `revise`, then `consolidate` | A trained checkpoint. `consolidate` needs the output of `revise` first. |

Running the binary with no arguments prints a usage list that does not include `route`, `hops`, `diverse`, `consolidate`, `fieldscore` or `expose`; the dispatch in `src/main.rs` has about 200 subcommands.

`verify` does not load weights and does not train. It prints the ledger states, and ends with `PASS: verification did not train, did not load weights, and did not invent a fact.`

One limit on reproducing the headline results:

- Most results from v0.10.32 onward are recorded from the training machine, and the sources of those runs are the scope files and `examples/` score files, not CI.

## Metric definitions

Each definition is the one the scope file or the code uses.

| Term | Definition | Source |
|---|---|---|
| route (`maslow route`) | One interface over 100 mixed inputs: 20 recognized structural queries, 20 unseen paraphrases, 20 multi-hop, 20 contradicted or incomplete, 20 unknown. The expected answer, route and whether a neural forward is allowed are written before the input is parsed. The ledger is asked first; the reader opens only if the grammar has nothing to say and the budget allows. | `SCOPE_v0.10.28.md`; `src/route.rs` |
| routing | Fraction of inputs whose chosen route (structural, neural, refused) matches the pre-written route | `src/route.rs`, `score` |
| semantic (structural) | Decision, spoken sentence and conflict text all match the pre-written expectation, with 0 forwards | `src/route.rs`, `score` |
| semantic (paraphrase) | The reader's fields (entity, context, relation, outcome) equal the pre-written fields. A mapping alone is not counted as understanding. | `SCOPE_v0.10.28.md` |
| false assertion | An input that produced a spoken answer when none was expected, or a different answer from the expected one | `src/route.rs`, `score` |
| refusal | An input with no expected spoken answer that produced none. This includes `missing` and withheld neural readings as well as `refused`. It is a count of "nothing said", not of "judged uncertain". | `src/route.rs`, `score` |
| neural activation / forward | A reader load, and a forward pass through it. Structural forwards are counted separately and must be 0. | `SCOPE_v0.10.28.md` |
| consolidate (`maslow consolidate`) | Derive frames from corrected exposures. A frame is kept only when the same alignment repeats at least three times and each open slot has at least two fillers. Scored on equivalent sentences filled structurally. No frame is written into the parser. | `SCOPE_v0.10.31.md`, "Consolidate, measured" |
| scale (`maslow scale`) | Admit 10,000 structural facts (entities `n0000` to `n9999`) whose expected answers are written before parsing, one at a time and as a batch, and time acquisition, load and query. | `SCOPE_v0.10.25.md` |
| median / p95 ask | Median and 95th-percentile time of a structural query against the ledger | `SCOPE_v0.10.23.md`, `SCOPE_v0.10.31.md` |
| entity, context, relation, outcome, exact | Per-field match of a reading against the pre-written fields. Exact means all four. | `SCOPE_v0.10.29.md`, `SCOPE_v0.10.31.md` |
| admitted | A reading whose lowest field confidence is at least 0.90. An admitted reading stays `unverified` and is not spoken. | `SCOPE_v0.10.30.md` |
| false admission | An admitted reading whose fields do not match the pre-written fields | `SCOPE_v0.10.29.md` |
| discovery k/n, precision, recall | Planted rules found among the candidates emitted, on a synthetic set with planted rules. `18/45` is 18 planted rules among 45 emitted candidates. | `SCOPE_v0.10.67.md` |
| false refusal | A refusal the pilot counts as wrong at a witness floor. The file gives the causes: one opposing witness can blank the rule for other entities. | `SCOPE_v0.10.67.md` |
| always-`is` line | The score of predicting `is` for every relation. It is the floor a relation score has to beat to say anything about polarity. | `SCOPE_v0.10.59.md`, `SCOPE_v0.10.71.md` |

## Measured results

Status for every row: not promoted. "Run on" is the hardware note from the section above.

### The ledger and the route interface

| Result | Value | Lock | Run on |
|---|---|---|---|
| Ledger states in the example run | 1 key each in `consistent`, `contradicted`, `unverified`, `absent` (4 retained, 2 consistent, 1 contradicted, 1 unverified, 0 invalid); retrieval used the ledger only, forwards 0 | v0.9.5.1; `README.md` | Not recorded |
| Route run, routing | 100/100 | v0.10.28, `SCOPE_v0.10.28.md` line 77 | README attributes to the IdeaPad |
| Route run, structural semantic | 60/60 | v0.10.28, line 78 | same |
| Route run, false assertions | 0 | v0.10.28, line 80 | same |
| Route run, refusal | 78/78 (counts every input with no expected spoken answer, including all 20 paraphrases and all 20 unknown inputs) | v0.10.28, line 81 | same |
| Route run, neural activations / forwards | 40 / 80; structural forwards 0 | v0.10.28, lines 82-84 | same |
| Reload without the checkpoint | Checkpoint not loaded, forwards 0 | v0.10.28 | same |
| Multi-hop walk | Two-, three- and four-step queries answered from separately stored links; five-step query missing; an unverified link refused; stops at six | v0.10.27, recapped in `SCOPE_v0.10.28.md` | Not recorded |

### Structural recall and scale

| Result | Value | Lock | Run on |
|---|---|---|---|
| Median ask, 10,001 indexed facts (one a contradiction) | 1,500 ns | v0.10.31 `adapt`, `SCOPE_v0.10.31.md` line 357 | Not recorded in the file |
| Median ask, 100 / 1,000 / 10,000 registered names | 1,400 ns at each size (p95 1,400 / 1,700 / 1,800 ns); 0 neural opens; the harness registered the names | v0.10.31 `vocab`, lines 322-326 | Not recorded in the file |
| Median query, repeated sentence, catalog of 10 to 1,000 patterns | About 2.2 µs (2,171 to 2,303 ns); single repeated sentence, not a mix of shapes | v0.10.31 `shape`, lines 511-521 | Not recorded in the file |
| Median query with 4 patterns after 100 / 1,000 / 10,000 exposures | 2,600 / 2,700 / 2,800 ns; full rebuild at 10,000 exposures took 2.1 s | v0.10.31 `pace`, lines 432-438 | Not recorded in the file |
| Neural parameters added in those runs | 0 (reader stays 70,235). The harness supplied the names and the corrections, so this is not the reader learning them. | v0.10.31 `vocab`, `mixed`, `adapt`, `revise`, `consolidate` | Not recorded in the file |
| 10,000-fact `scale` protocol | The protocol and its test exist (`tests/scale_run.rs`). `SCOPE_v0.10.25.md` records the protocol, not timings. | v0.10.25 | Not recorded |

The medians in the rows above range from 1,400 ns to 2,800 ns. None is below 1 µs.

### Structural generalization and rules

| Result | Value | Lock | Run on |
|---|---|---|---|
| `consolidate`: equivalent sentences filled structurally | 40/40; 8 frames derived from 100 corrected exposures; wrong 0; neural opens 0; no fact stored. 55 of the reused labels were supplied by the harness. | v0.10.31, lines 391-407 | Not recorded in the file |
| Frozen reference, planted-rule discovery | Discovery 18/45, precision 0.40, recall 1.00 over five seeds; validator selection 10/10 against the supplied pattern; incorrect licenses 0; neural opens 0 | v0.10.67, v0.10.68 | Training machine, specification not recorded |
| `exact` | 15/15 exact sentences on the reference seeds and 15/15 on the unseen seeds; 75 candidates, 15 admitted in each group; neural opens 0 | v0.10.68, `CHANGELOG.md` | Training machine |
| `apart` | Three fill-and-sound seeds: 18 candidates seen, 9 kept, 9/9 sentences matched; neural opens 0; the excuse rule is programmed | v0.10.69 | Training machine |

These are scored against planted rules in synthetic sets. In v0.10.67 the retained rule was the planted one, and `SCOPE_v0.10.67.md` says that choosing it from the 45 candidates was not tested. v0.10.68 then judged every discovered candidate without the expected rule. The exclusion of an irrelevant context in `exact` and `apart` is a programmed distinction, not a discovered cause (`CHANGELOG.md`).

### Side file, not in service

The locked reader is still v0.9.4.7. These rows are a 122,011-parameter side file. It was not promoted.

| Result | Value | Lock | Run on |
|---|---|---|---|
| Inspected stress suite, exact | 29/29. Nine copula sentences stayed exact. The second fact was 3/4. `neither` did not assert gray or green. No sentence was stored. | v0.10.102 `lemma`, `SCOPE_v0.10.102.md` | Training machine, 2,054,483 µs, 80 steps. Specification not recorded. |
| Original twenty, ledger pointer, on that run | 20/20. The raw route score on those paraphrases remains 1/20. These are not the same measurement. | v0.10.102 | same |
| Locked reader parameters on that run | 70,235, not written. Side file 122,011, not in service. | v0.10.102 | same |

The 29/29 uses programmed frames written while that suite was being read: a color word cannot be the entity, a color stem is the ledger word, and a one-clause relative does not keep an interior context. `though white by day` still does not emit its second fact.

| Result | Value | Lock | Run on |
|---|---|---|---|
| Held-out sentences, exact | 15/21. No rule was added. The inspected thirty stayed 29/29. The second fact was 1/3. The reject row held. `redness` and `brownish` stayed surface forms. `because` was read as the subordinate clause. `are` was read as the entity. | v0.10.103 `hold`, `SCOPE_v0.10.103.md` | Training machine, 1,944,511 µs, 80 steps. Specification not recorded. |
| Same 21 sentences after four rules | 21/21. The second fact was 3/3. The reject row held. The inspected thirty stayed 29/29. This is not a new held-out. The 15/21 remains the count with no rule added. | v0.10.104 `stem`, `SCOPE_v0.10.104.md` | Training machine, 1,891,349 µs, 80 steps. Specification not recorded. |
| Untouched sentences after those rules, exact | 16/22. No rule was added. All ten copulas matched. The second fact was 1/4. The reject row held. The inspected thirty stayed 29/29. | v0.10.105 `fresh`, `SCOPE_v0.10.105.md` | Training machine, 1,914,155 µs, 80 steps. Specification not recorded. |
| Promotion gate | Three of four lines. Structural forwards 0 on 60 inputs. False consistent 0. Side ahead of locked: paraphrase raw 9 against 0, ledger 20; stress raw 20 against 1, ledger 29. Recall median 2000 ns on 201 asks. The line requires under 2000 ns. The checkpoint was not written. | v0.10.106 `promote`, `SCOPE_v0.10.106.md` | Training machine. Specification not recorded. |
| Same 22 sentences after the predicate swap | 17/22. The second fact was 2/4. The reject row held. The inspected thirty stayed 29/29. The warm median of 1,000 asks was 1,900 ns. This is not a new held-out. The 16/22 remains the count with no rule added. The checkpoint was not written. | v0.10.107 `fit`, `SCOPE_v0.10.107.md` | Training machine. Specification not recorded. |
| Route paraphrase, side file, closed heads | 1/20. The locked route is also 1/20. Structural forwards 0. False assertions 0. Consistent paraphrases 0. Recall median 1,900 ns. The promotion file was not written. The ledger 20/20 did not appear on this scorer. | v0.10.108 `live`, `SCOPE_v0.10.108.md` | Training machine. Specification not recorded. |
| Route paraphrase, clause and stem path | 20/20. Above the locked closed-head count of 1/20. Structural forwards 0. False assertions 0. Consistent paraphrases 0. Recall median 2,000 ns. The line requires under 2,000 ns. The promotion file was not written. This is not the closed-head score. | v0.10.109 `pipe`, `SCOPE_v0.10.109.md` | Training machine. Specification not recorded. |
| Route file written, clause and stem path | 20/20. Recall median 1,909 ns per ask, from 100 samples of 100 asks. Under 2,000 ns. Structural forwards 0. False assertions 0. Consistent paraphrases 0. The training machine wrote `maslow_v01110_route.safetensors`. The locked file was not written. `maslow route` opens the new file. This is not the closed-head 1/20. The bytes are not in the repository. | v0.10.110 `seat`, `SCOPE_v0.10.110.md` | Training machine. Specification not recorded. |
| New nouns inside existing frames | 20/20 exact. Second fact 2/2. Reject held. Nothing stored. Not promoted. The damp fragment was emitted and not scored. The earlier untouched count stays 16/22. This is not a construction the path did not already handle. | v0.10.112 `gain`, `SCOPE_v0.10.112.md` | Training machine, 2,010,808 µs, 80 steps. Specification not recorded. |
| One fact, two documents | Emitted `chert is gray`. One witness was not enough. A copy did not count. Two documents made it `consistent`. Reload kept it. One contradiction blocked it. Other `gain` rows admitted 0. Not promoted. This is one fact, not the route 20/20. | v0.10.113 `persist`, `SCOPE_v0.10.113.md` | Training machine. Specification not recorded. |
| Locked file, same twenty paraphrases | 15/20. The side file scored 20/20. All five misses lose a gold word past byte 32: `daylig`, `dayligh`, `dayli`, and the absent `day` and `sky`. `dayligh` also took the entity slot. Not a clean ablation of the second block. Nothing stored. Not promoted. INT4 was not run. | v0.10.114 `contract`, `SCOPE_v0.10.114.md` | Training machine. Specification not recorded. |
| Own fields, parser admits none | 0/8 mean. 0/8 sum. 0/8 closed heads. Parser admitted 0. Mean relation 2/8, below always-`is` at 4/8. Mean outcome word 8/8. Mean entity 0/8. Phase 1 closed false. Nothing stored. Not promoted. Phases 2, 3, and 4 did not run. | v0.10.115 `bare`, `SCOPE_v0.10.115.md` | Training machine. Specification not recorded. |
| Own relation against always-`is` | Mean 2/8. Sum 0/8. Negation 0/4. Always predicting `is` is 4/8. The two matches were both gold `is`. `silt is not white` was read as `is` and did not count. Phase 2 closed false. No rule added. Nothing stored. Not promoted. Phases 3 and 4 did not run. Phase 1 stays 0/8. | v0.10.116 `above`, `SCOPE_v0.10.116.md` | Training machine. Specification not recorded. |
| Matched own reading retained | 0/8 matched. Documents applied false. Admitted 0. Contradiction not reached. Phase 3 closed false. Nothing stored. Not promoted. Phase 4 did not run. Phase 1 stays 0/8. Phase 2 stays 2/8. | v0.10.117 `kept`, `SCOPE_v0.10.117.md` | Training machine. Specification not recorded. |
| Reader in service | The file `route` opens is `maslow_v01110_route.safetensors`, 122,011 parameters, frame path. It was not scored. The scored file was the locked reader, 70,235 parameters, matched 0/8. Same reader false. Phase 4 closed false. Nothing written. Not promoted. | v0.10.118 `service`, `SCOPE_v0.10.118.md` | Training machine. Specification not recorded. |
| Own fields, new reader | Mean 6/8. Sum 4/8. Mean relation 7/8, above always-`is` at 4/8. Negation 4/4. `loam` abstained on relation. `puck` put `not` in the outcome slot. Sum also abstained on relation for `kelp` and `gnat`. Documents applied false. Admitted 0. Route file unchanged. Path closed false. Locked file not overwritten. | v0.10.119 `own`, `SCOPE_v0.10.119.md` | Training machine. Specification not recorded. |
| Heavier operation cue | Mean 6/8. Sum 6/8, up from 4/8. Mean relation 7/8. Negation 4/4. `loam` and `gnat` matched on both readings. `kelp` abstained on the relation. `puck` still put `not` in the outcome slot. Documents applied false. Admitted 0. Route file unchanged. The v0.10.119 score stays. Path closed false. | v0.10.120 `slot`, `SCOPE_v0.10.120.md` | Training machine. Specification not recorded. |
| Matched rows retained | 6 retained: `brine`, `loam`, `gnat`, `wren`, `vole`, `moth`. `kelp` abstained, not retained. `puck` put `not` in the outcome slot, not retained. Mean 6/8. Sum 6/8. Contradiction blocked 6. Route file unchanged. Path closed false. The v0.10.120 score stays. | v0.10.121 `fold`, `SCOPE_v0.10.121.md` | Training machine. Specification not recorded. |
| Decoder margin | Mean 5/8. Sum 5/8. Mean relation 6/8, above always-`is` at 4/8. Negation 3/4. `kelp` still abstained. `puck` still put `not` in the outcome slot. `loam` abstained on the sum. `wren` dropped `not` on the mean. Documents applied false. Admitted 0. Route file unchanged. The v0.10.121 score stays six retained. Path closed false. | v0.10.122 `seal`, `SCOPE_v0.10.122.md` | Training machine. Specification not recorded. |
| Operation-margin ablation | Regression 6/8 and 6/8, matching slot and above seal. Fresh mean 5/8. Fresh sum 6/8. Fresh not stored. `kelp` operation sum `green` 0.7367 over `is` 0.2604. `puck` operation sum `not` 1.0000, outcome sum `not` 0.7212 over `black` 0.2708. `slug` operation on `green`. `carp` operation on `mesa`. Mean context of `mink` was `at`. Admitted 0. Service file not installed. Step 4 open. 70,235 parameters. | v0.10.123 `ablate`, `SCOPE_v0.10.123.md` | Training machine. Specification not recorded. |
| Factorial margins | Yield regression 5/8 and 5/8. Joint regression 6/8 and 6/8, matching slot and ablate. Fresh mean 3/8 and fresh sum 4/8 on both arms. Yield `loam` operation sum `at` 0.7892. Joint `puck` outcome sum `not` 0.8239 over `black` 0.1716. Joint `kelp` operation sum `green` 0.8415 over `is` 0.1544. Admitted 0. Service file not installed. Fresh was not an install gate. Step 4 open. 70,235 parameters. | v0.10.124 `factor`, `SCOPE_v0.10.124.md` | Training machine. Specification not recorded. |
| Polarity pairs | Exposure 800/800 on every run. Seed 0 identical: reserved 7/8 and 5/8, affirmative 1/4, negative 4/4, regression 6/8 and 6/8. Paired seed 1: reserved 7/8 and 7/8, affirmative 3/4, regression 7/8 and 7/8. `puck` outcome sum `black` 0.7274 over `not` 0.2680. `kelp` stayed on `green`. `buck` context was `buck`, not `rim`. Paired seed 2 reserved sum returned to 5/8. Breaking pairs dropped regression to 5/8 and 5/8. Admitted 0. Service file not installed. Step 4 open. 70,235 parameters. | v0.10.125 `paired`, `SCOPE_v0.10.125.md` | Training machine. Specification not recorded. |
| Split cue weight | Shared order, 800/800. Slot new suite 4/8 and 4/8, affirmative 1/4, negative 3/4. Even new suite 6/8 and 6/8, affirmative 2/4, negative 4/4. `ibex` operation sum `is` 0.6902 over `gray` 0.2509. `pika` outcome sum `blue` 0.7837 over `not` 0.1293. `coot` stayed `green` 0.9055 over `is` 0.0559. `dace` stayed `white` 0.7521. Original eight, not the gate, 8/8 and 8/8. `kelp` operation sum `is` 0.7657 over `green` 0.2195. `puck` outcome sum `black` 0.8075 over `not` 0.1722. Reserved mean fell 7/8 to 6/8. `buck` outcome sum `at` 0.7143 over `dark` 0.2851. Context copied entity 0. Admitted 0. Service file not installed. Step 4 open. 70,235 parameters. | v0.10.126 `even`, `SCOPE_v0.10.126.md` | Training machine. Specification not recorded. |
| Order crossed with cue weight | 64 sentences. Seed 0 agreed: slot 43/64 and 43/64, even 55/64 and 54/64. Affirmative 18/32 against 21/32. Negative 23/32 against 31/32. Later seeds: slot paired 54/54 and 54/55, above slot existing 46/44 and 49/50. Even paired 43/44 and 45/48, below even existing 51/48 and 50/48. Best sum 55/64. `cod is white at berg` was `cod\|cod` on the existing order. Admitted 0. Service file not installed. Step 4 open. 70,235 parameters. | v0.10.127 `cross`, `SCOPE_v0.10.127.md` | Training machine. Specification not recorded. |
| Longer acquisition | Same reader. Cells B and C. Marks at 200, 400, and 800 on one trajectory. All six 200-step scores matched v0.10.127. Best 800-step wide reading 57/64 and 55/64, from B seed 0, whose 200-step score was 55/64 and 54/64. That holdout went 28/32 and 26/32, then 18/32 and 19/32, then 18/32 and 20/32. Affirmative 16/16 and negative 2/16 at 800. Best holdout stayed C seed 2 at 200 steps, 27/32 and 27/32, then 25/32 and 27/32 at 800. Admitted 0. Promotion disabled. Service file not installed. Step 4 open. 70,235 parameters. | v0.10.128 `budget`, `SCOPE_v0.10.128.md` | Training machine. Specification not recorded. |
| One score per word | Original eight 4/8 and 4/8. Affirmative 4/4, including `kelp`. Negative 0/4. `wren`, `vole`, and `moth` operation `is`. `puck` operation `not`, outcome `not`. Wide 53/64 and 53/64. Sealed 17/32 and 17/32. Not a paired comparison with v0.10.127. Admitted 0. Service file not installed. Step 4 open. 70,235 parameters. | v0.10.129 `word`, `SCOPE_v0.10.129.md` | Training machine. Specification not recorded. |
| Loss apart from decoder | Same lesson, three seeds. Slot byte wide 43/43, 46/44, 49/50. Slot word wide 52/54, 55/55, 57/59. Word byte wide 53/52, 58/59, 57/58. Word word wide 53/53, 55/55, 55/56. Seed 0 of the last arm repeated v0.10.129: held 4/8, wide 53/53, sealed 17/17. On the same slot file the word decoder raised wide and left wide negatives unchanged at 23, 27, and 26. On the same word file the byte decoder held 6/8 where the word decoder held 4/8. Sealed stayed below 24/32. Held 8/8 on one slot-word seed was not the gate. Admitted 0. Service file not installed. Step 4 open. 70,235 parameters. | v0.10.130 `grid`, `SCOPE_v0.10.130.md` | Training machine. Specification not recorded. |
| Lexical spread | Same loss, same decoder, same start. Existing lesson 39/64 and 40/64, 47/64 and 48/64, 44/64 and 44/64. Pairs 11, 15/16, 14/13 of 32. False affirmation 1/32. Operation `not` 31/32. Diverse lesson 64/64 and 64/64 on three order seeds. Pairs 32/32. Abstain 0. Held, not the gate, 8/8 and 8/8. Admitted 32 affirmatives. Negatives not stored. Contradiction blocked 32. Diverse seed 0 installed. `seated` opens it ahead of the 122,011-parameter file. Locked checkpoint not overwritten. Four frozen step-4 rows stay failed. 70,235 parameters. | v0.10.131 `spread`, `SCOPE_v0.10.131.md` | Training machine. Specification not recorded. |
| Seated 32-byte file, original twenty | Paraphrase 0/20. Routing 100/100. Structural semantic 60/60. Structural forwards 0. False assertions 0. Refusal 78/78. Neural activations 40. Neural forwards 80. The log says "promoted side file" and does not name the file. The word file was not installed, so `seated` opened the diverse seed-0 file. Not the 20/20 clause-and-stem score. Not the 64/64 spread score. | v0.10.132 `route`, `SCOPE_v0.10.132.md` | Training machine. Specification not recorded. |

## Failures and negative results

These are recorded in the repository as they are. They are part of the evidence.

| Result | Value | Lock |
|---|---|---|
| Unseen paraphrase score | **1/20.** The 19 misses were not stored and not asserted. The run withholds every neural reading, including the matching one, so this is not a count of parses the system judged uncertain. | v0.10.28, `SCOPE_v0.10.28.md` lines 79, 87 |
| Reader confidence as a gate | v0.10.29 field-score run: the one exact reading (`the day sky is not gray`) had confidence 0.728 and was withheld at the 0.90 threshold. Four readings were admitted at 0.968 to 0.997 confidence and all four were wrong (context misses). Admitted readings stay `unverified` and are not spoken. | v0.10.29, `SCOPE_v0.10.29.md` |
| 20 extra steps of exposure | Exact moved 1/20 to 3/20; context 9/20 to 20/20; relation 6/20 to 8/20; outcome 10/20 to 11/20. A 64-byte window with no new weights gave the same totals. | v0.10.31, `SCOPE_v0.10.31.md` lines 17-30 |
| Pointer misses | The entity role attended to `stays` rather than `sky` on `blue stays on the day sky`; the operation role did not select `not`. | v0.10.31, lines 111 and 115 |
| `warm` relation score | Warm mean relation 6/8, below the 7/8 of always predicting `is`; six hits are the word `is`; negation read as `is`; no full sentence matched | v0.10.59 |
| `blind` rule application | On unseen entities, 2 correct, 2 incorrect and 5 refusals. The two incorrect predictions ignored an explicit `is not`. Predictions were not stored. | v0.10.52 |
| Reader proposals on unfamiliar words | `quartz is blue` mapped to `snow\|night\|is\|blue` (unverified, 0 witnesses). Sixteen unfamiliar sentences gave fourteen proposals, none using the file vocabulary. | v0.10.42, v0.10.43 |
| False refusals in the rule pilot | 15 of 30 at each floor. A contradiction on one entity blanks the rule for the others. Not retuned. | v0.10.67, v0.10.68 |
| `carry` | The parser admitted 0 of 8 unfamiliar sentences; the reader ran 16 forwards and matched 0 of 8 full sentences; nothing was carried | v0.10.70 |
| `expose` | Side file relation 4/8, equal to the always-`is` line; negation 1/4; full 2/8; implicit relation empty on 4/4; no neural proposal stored | v0.10.71 |
| Standing inconsistency | One live witness can leave a standing `consistent`; one contradicting witness is not enough to block a license at the live threshold | `ROADMAP_LOCK.md` |

## Not run, not started, or not achieved

| Item | Status | Source |
|---|---|---|
| v0.10.53 `oppose` | Implemented. The training machine has not pasted this run. | `SCOPE_v0.10.53.md` |
| v0.10.60 `balance` | Implemented. The training machine has not pasted this run. | `SCOPE_v0.10.60.md` |
| `capacity` (v0.10.31) | Opens only as a report. A larger model is not constructed. | `SCOPE_v0.10.31.md` |
| Step 4: unify neural acquisition and structural retention | The four frozen rows stay failed. A later diverse-lesson reader was exact on 32 new pairs in the same template and is the file `seated` opens. That does not rewrite `bare`, `above`, `kept`, or `service`. | `ROADMAP_LOCK.md`, `SCOPE_v0.10.115.md`, `SCOPE_v0.10.131.md` |
| `walk` (v0.10.132) | One new sentence, `quoll is gray at voel`. Entity and context new. Outcome `gray` already known. Decoded `quoll\|voel\|is\|gray`. Decision withheld. Surface empty before a witness. Neural proposal admitted 1. One parsed file made it `consistent`. A copy did not count. Reload forwards 0. Recall reconstructed the sentence with the reader closed. One contradiction emptied the next recall. File not rewritten. Not a suite. Not the 0/20 on the original twenty. Step 4 stays open. 70,235 parameters. | `SCOPE_v0.10.132.md` | Training machine. Specification not recorded. |
| `hue` (v0.10.137) | Ran. Both poolings `addax\|coulee\|\|white`. Operation word `white` on both. Relation empty. Exact false, not the gate. Forwards 2. Admitted 0. Clash not applied. Blocked color false. A miss, not a blocked color. Reload forwards 0. Reader stayed closed. Agreeing file not sent. `serve` not called. The original twenty were not scored. File not rewritten. Phase 1 closed false. Step 4 stays open. | `SCOPE_v0.10.137.md` | Training machine. Specification not recorded. |
| `mass` (v0.10.138) | Ran. Did not train. Hue reread, not rewritten: operation `white` both, white 0.8573 sum and 0.1715 mean. Seen affirmative operation `is` 6/7 sum and 7/7 mean. The sum miss was `serval`; the mean put `is` back. Seen negative operation `not` 4/4 and 4/4. `bongo` stayed on `green`. Sealed 16 pairs: operation `is` 11/16 sum and 14/16 mean, operation `not` 13/16 and 13/16, color win 1/32 (`duiker` orange, mean did not overturn it), relation empty 7/32 sum and 2/32 mean. Not a full-field score. No sentence selected. Admitted 0. Clash not applied. The read printed PASS. The parent rejected its own wording and did not reload. File not rewritten. Phase 1 closed false. The original twenty were not scored. Step 4 stays open. | `SCOPE_v0.10.138.md` | Training machine. Specification not recorded. |
| `corroborate` (v0.10.143) | Ran. Did not train. Not a new generalization. All four live means admitted and `consistent`. Served structural, forwards 0, fallback false. Surfaces `dama is gray at mudflats`, `serow is blue at salar`, `takin is dark at chott`, `zoril is not black at hofuf`. Reload forwards 0. Reader closed. One opposing document left each `contradicted`, recall `refused`, surface empty. Fields closed true. The prepared fields were a gate. The recorded line `match is not the gate` is false. The fields were not the admission. Contradiction phases not rerun. INT4 not run. Step 4 stays open. Not an independent generalization. | `SCOPE_v0.10.143.md` | Training machine. Specification not recorded. |
| `three` (v0.10.142) | Ran. Did not train. Not a new generalization. Both poolings `mara\|saltflat\|is\|gray`. Live mean admitted 1. Query `what is mara at saltflat` was `refused`. Serve route structural. Serve forwards 0. Fallback false. Second forward not admitted. Standing stayed `contradicted`. Neural facts 1. Reload forwards 0. Recall `refused`. Surface empty. Reader stayed closed. Four consistent field cycles not run. Phase 3 closed true. Step 4 stays open. | `SCOPE_v0.10.142.md` | Training machine. Specification not recorded. |
| `two` (v0.10.141) | Ran. Did not train. Not a new generalization. Both poolings `mara\|saltflat\|is\|gray`. Live mean admitted 1. `blue` first, standing `contradicted`. Matching `gray` second. Copy counted false. Mean stayed `contradicted`. Clash color stayed `contradicted`. Restored false. Reload forwards 0. Recall `refused`. Surface empty. Reader stayed closed. `serve` not called. Phase 2 closed true. Phase 3 not run. Step 4 stays open. | `SCOPE_v0.10.141.md` | Training machine. Specification not recorded. |
| `one` (v0.10.140) | Ran. Did not train. Both poolings `mara\|saltflat\|is\|gray`. Operation `is`. Rows record matched and was not admitted. Gold not admitted. Live mean admitted 1. Standing `unverified`, then `blue` left it `contradicted`. Copy counted false. Reload forwards 0. Recall `refused`. Surface empty. Reader stayed closed. Agreeing file not sent. `serve` not called. Phase 1 closed true. Phase 2 not run. Step 4 stays open. | `SCOPE_v0.10.140.md` | Training machine. Specification not recorded. |
| `rows` (v0.10.139) | Ran. Did not train. Mass regression held, including the color wins and the three lost negations. Holdout operation `is` or `not` 22/24 sum and 23/24 mean. Misses: `indri` orange both, `loris` yellow on the sum. `gray` moved later and the operation stayed `is`. `chipmunk` outcome was the word `is`. Four new negatives kept `not`. That does not clear the regression. Entity row was the name on 24/24. Other rows still took the name, the color, `is`, or `at`. No cause assigned. No sentence selected. Admitted 0. Reload forwards 0. File not rewritten. Phase 1 stays open. | `SCOPE_v0.10.139.md` | Training machine. Specification not recorded. |
| `withhold` (v0.10.171) | Ran on the published weights and again on the training machine. The logs match. Nothing trained. Withheld `during daylight the sky is blue` stayed `during\|is\|\|blue`. Known `chert is gray` stayed exact. Documents 2, no pipe row, no span target, trainer not called. Weights moved false. New field false. Not installed. Window 32. Scale not run. Autonomous learning false. | `SCOPE_v0.10.171.md` | Training machine. Specification not recorded. |
| `cascade` (v0.10.170) | Ran on the published weights and again on the training machine. The logs match. Nothing trained. Window unchanged. In window 14, seated 0 of 14, second area 14 of 14, asserted false. Over window 6, both readers closed. One proposal needed two documents, then emptied. Structural 60 of 60, forwards 0. Unknowns did not open the second area. `serve`, `areas`, and `route` not rewritten. | `SCOPE_v0.10.170.md` | Training machine. Specification not recorded. |
| `unified` (v0.10.169) | Ran on the published weights and again on the training machine. The logs match. Nothing trained. `serve` scored the twenty: exact 0 of 20, truncated 6, unresolved 14. Neither neural file opened. Structural 60 of 60, forwards 0. Unknowns asserted 0. `tell sky day` refused as contradicted. Ledger not rewritten. Three hashes held. Not the route line and not the areas line. | `SCOPE_v0.10.169.md` | Training machine. Specification not recorded. |
| `joint` (v0.10.168) | Ran on the published weights and again on the training machine. The logs match. `route` unchanged. Opened the seated file only. Second area false. Paraphrase 0 of 20. Structural 60 of 60, forwards 0. Unknowns empty 20, asserted 0. One second-area tuple needed two documents, then emptied. Together false. Earlier lines not rewritten. | `SCOPE_v0.10.168.md` | Training machine. Specification not recorded. |
| `areas` (v0.10.167) | Ran on the published weights and again on the training machine. The logs match. Nothing trained. Structural 60 of 60, forwards 0. Second area opened 0 times on structural queries and 0 times on unknowns. Seated `point_split` mean 0 of 20. Second area then 20 of 20. Existing clause-and-stem path. New result false. Benchmark stays open. Three hashes held. | `SCOPE_v0.10.167.md` | Training machine. Specification not recorded. |
| `close4` (v0.10.166) | Ran. Nothing trained. Bare eight only. Phase 1: 8 of 8 and 8 of 8. Phase 2: 8 of 8 and 8 of 8. Phase 3: `chert is gray` kept, then emptied. Phase 4: seated file scored, locked file not scored. Both hashes held and differ. Forwards 16. `step 4 closed true.` Not a generalization result. | `SCOPE_v0.10.166.md` | Training machine. Specification not recorded. |
| `route` after `close4` (v0.10.28 command) | Opened `maslow_v01119_own.safetensors`. No hash printed. Nothing trained. Routing 100/100. Structural semantic 60/60. Structural forwards 0. Paraphrase semantic 0/20 from the mean of `point_split`, not `LocalModel::read`. Closed-head count stays 1/20. The earlier seated reader was already 0/20 on this line, before `peak`. False assertions 0. Refusal 78/78. Neural activations 40. Neural forwards 80. Benchmark stays open. The old promotion sentence is not a promotion. | `SCOPE_v0.10.166.md` | Training machine. Specification not recorded. |
| `inservice` (v0.10.165) | Ran. Nothing trained. Architecture unchanged. Seated SHA-256 `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked SHA-256 `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Same bytes false. Matched 8 of 8. Forwards 16. Phase 4 closed. Step 4 closed because phases 1 through 3 were already closed on this file. | `SCOPE_v0.10.165.md` | Training machine. Specification not recorded. |
| `over`, `retain` (v0.10.164) | Ran. Nothing trained. Phase 2 closed: relation 8 of 8 and 8 of 8, against always-`is` at 4 of 8. Forwards 16. Phase 3 closed: all eight matched, `chert is gray` admitted 1, reload reconstructed it with the reader closed, one contradiction emptied the recall. Phase 4 not run. Step 4 stays open. | `SCOPE_v0.10.164.md` | Training machine. Specification not recorded. |
| `eight` on the seated peak copy (v0.10.146 command, v0.10.163 file) | Ran. Not trained again. 70,235 parameters. One block. Bare eight 8 of 8 and 8 of 8. Relation 8 of 8 and 8 of 8, against always-`is` at 4 of 8. Admitted 0. Forwards 16. `phase 1 closed true`. `phase 2 not run`. Phases 3 and 4 not run. Step 4 stays open. | `SCOPE_v0.10.163.md` | Training machine. Specification not recorded. |
| `peak` (v0.10.163) | Ran. Then seated. 70,235 parameters. One block. Margin lesson. Existing rank, plus the hottest logit inside `black`. Unseated bare eight 8 of 8 and 8 of 8. `basalt` absent 0.2160 against word mean 0.0947. Negative with no place 5 of 5. Relation misses 2. Explicit regressions 1. Reserved 6 of 8 and 8 of 8. | `SCOPE_v0.10.163.md` | Training machine. Specification not recorded. |
| `align` (v0.10.162) | Ran. Nothing installed. 70,235 parameters. Margin lesson. Aligned rank matched the control. Relation misses 0. Explicit regressions 1. Negative with no place 4 of 5. Bare eight 7 of 8 and 7 of 8. `basalt` absent 0.0519 against word mean 0.1318. Fresh 1 of 8 and 3 of 8. Phase 1 stays open. | `SCOPE_v0.10.162.md` | Training machine. Specification not recorded. |
| `margin` (v0.10.161) | Ran. Nothing installed. 70,235 parameters. Gray lesson plus eight 19-byte `is not black` rows. Relation misses 0. Explicit regressions 1. Negative with no place 4 of 5 and 4 of 5. Bare eight 7 of 8 and 7 of 8. `basalt` absent 0.1111 against word mean 0.1302. Reserved 5 of 8 and 5 of 8. Phase 1 stays open. | `SCOPE_v0.10.161.md` | Training machine. Specification not recorded. |
| `gray` (v0.10.160) | Ran. Nothing installed. 70,235 parameters. Full block plus six `gray at` a c-place rows. Explicit regressions 1. Negative with no place 4 of 5 and 4 of 5. Reserved sum 5 of 8, mean 7 of 8. `black` and `green` stayed peaked. Phase 1 stays open. | `SCOPE_v0.10.160.md` | Training machine. Specification not recorded. |
| `block` (v0.10.159) | Ran. Nothing installed. 70,235 parameters. Full block and context row written. Embeddings and other roles stayed put. Relation misses 0. Explicit regressions 1. Negative with no place 4 of 5 and 4 of 5. Reserved 5 of 8 and 5 of 8. `black` and `green` stayed peaked. Phase 1 stays open. | `SCOPE_v0.10.159.md` | Training machine. Specification not recorded. |
| `trace` (v0.10.158) | Ran. Nothing written. 70,235 parameters. Decoder unchanged. `cay` exact. Absent on `black`, `yellow`, `green`, and `white` was 0.0000, 0.0005, 0.0001, and 0.0244. Context-row gradients on those four were 19.45, 14.37, 16.41, and 14.65. Phase 1 stays open. | `SCOPE_v0.10.158.md` | Training machine. Specification not recorded. |
| `out` (v0.10.157) | Ran. Nothing installed. 70,235 parameters. Attention output written on the locked `keys` recipe. Query and feed-forward stayed put. Relation misses 0. Explicit regressions 0. Negative with no place 2 of 5 and 2 of 5. Reserved 5 of 8 and 5 of 8. Peaked colors stayed. Phase 1 stays open. | `SCOPE_v0.10.157.md` | Training machine. Specification not recorded. |
| `offset` (v0.10.156) | Built. Not run. Writes positions, query, and feed-forward with the key and value. Replay is 18 short places and 18 short unplaced colors. Byte embeddings stay put. 70,235 parameters. Nothing installed. Phase 1 stays open. | `SCOPE_v0.10.156.md` |
| `embed` (v0.10.155) | Ran. Nothing installed. 70,235 parameters. Byte embeddings written. Query and feed-forward stayed put. Relation misses 0. Explicit regressions 0. Negative with no place 2 of 5 and 2 of 5. Reserved 5 of 8 and 5 of 8. Peaked colors stayed. Phase 1 stays open. | `SCOPE_v0.10.155.md` | Training machine. Specification not recorded. |
| `query` (v0.10.154) | Ran. Nothing installed. 70,235 parameters. Query and feed-forward written. Relation misses 0. Explicit regressions 1. Negative with no place 2 of 5 and 2 of 5. Reserved 5 of 8 and 5 of 8. Peaked colors stayed. Phase 1 stays open. | `SCOPE_v0.10.154.md` | Training machine. Specification not recorded. |
| `keys` (v0.10.153) | Ran. Nothing installed. 70,235 parameters. Key and value written. Query and other roles stayed put. Relation misses 0. Explicit regressions 0. Negative with no place 2 of 5 and 2 of 5. Reserved 5 of 8 and 5 of 8. Peaked colors stayed. Phase 1 stays open. | `SCOPE_v0.10.153.md` | Training machine. Specification not recorded. |
| `rank` (v0.10.152) | Ran. Nothing installed. 70,235 parameters. Relation misses 0. Explicit regressions 0. Negative with no place 2 of 5 and 2 of 5. Reserved 5 of 8 and 5 of 8. `black`, `yellow`, and `green` stayed below 0.20 absent. Phase 1 stays open. | `SCOPE_v0.10.152.md` | Training machine. Specification not recorded. |
| `edge` (v0.10.151) | Ran. Nothing installed. 70,235 parameters. Relation misses 0. Explicit regressions 0. Negative with no place 2 of 5 and 2 of 5. Reserved 5 of 8 and 5 of 8. Peaked colors stayed. Phase 1 stays open. | `SCOPE_v0.10.151.md` | Training machine. Specification not recorded. |
| `norm` (v0.10.150) | Ran. Nothing installed. 70,235 parameters. Relation misses 0. Explicit regressions 0. Negative with no place 2 of 5 and 2 of 5. Reserved 5 of 8 and 5 of 8. Phase 1 stays open. | `SCOPE_v0.10.150.md` | Training machine. Specification not recorded. |
| `gap` (v0.10.149) | Ran. Nothing installed. 70,235 parameters. Relation misses 0. Explicit regressions 0. Negative with no place: sum 0 of 5, mean 1 of 5. Reserved sum 3 of 8, mean 5 of 8. Phase 1 stays open. | `SCOPE_v0.10.149.md` | Training machine. Specification not recorded. |
| `arms` (v0.10.148) | Ran. Nothing installed. 70,235 parameters. A bare 5/8 and 4/8, holdout 6/8 and 5/8. B relation 16/16 and 16/16, bare 5/8 and 5/8, holdout 6/8 and 6/8. C relation 12/16 and 12/16, bare 4/8 and 4/8, holdout 5/8 and 6/8. Phase 1 stays open. | `SCOPE_v0.10.148.md` | Training machine. Specification not recorded. |
| `place` (v0.10.147) | Ran. Copy only. 200 steps. 70,235 parameters. Installed file unchanged. Mean full 4 of 8. Sum full 3 of 8. Not seated. Phase 1 stays the `eight` score. Step 4 stays open. | `SCOPE_v0.10.147.md` | Training machine. Specification not recorded. |
| `eight` (v0.10.146) | Ran. Did not train. Mean full 3 of 8. Sum full 3 of 8. Matches: `fern`, `yew`, `thorn`. Five misses fill the context slot. Relation 8 of 8 and 8 of 8, not phase 2. Admitted 0. Forwards 16. Reload forwards 0. `bare` row not rewritten. Phase 1 closed false. Phases 2, 3, and 4 not run. Step 4 stays open. | `SCOPE_v0.10.146.md` | Training machine. Specification not recorded. |
| v0.10.145 step 4 | Locked. Not run. Four phases on the `bare` eight. Both poolings must match. Both relation counts must beat always-`is` at 4 of 8. Two non-copy documents, not one. The matching reader must be the reader in service. `bare`, `above`, `kept`, and `service` stay failed. The evidence lifecycle is not this close. The original twenty are not this close. Step 4 stays open. | `SCOPE_v0.10.145.md` |
| v0.10.136 three phases | Locked. Phase 1 closed as `one` v0.10.140. Phase 2 closed as `two` v0.10.141. Phase 3 closed as `three` v0.10.142. The four consistent field cycles closed as `corroborate` v0.10.143. One opposing document emptied each recall. The reader was not trained. Step 4 stays open. | `SCOPE_v0.10.136.md` |
| `stand` (v0.10.135) | `route` paraphrase 0/20. Structural 60/60. Forwards on structure 0. False assertions 0. `hyrax` and `serval` exact, corroborated by a non-input `the` file, reconstructed at 0 forwards, then denied. `nyala` exact and left `contradicted` by the opposite copula before agreement. `bongo is green at playa` read as `bongo\|playa\|\|green` and not admitted. Exact 3/4, not the gate. File not rewritten. Step 4 stays open. | `SCOPE_v0.10.135.md` | Training machine. Specification not recorded. |
| `plain` (v0.10.134) | Admitted 8/8 on the frozen 70,235-parameter file. Exact 7/8, not the gate. `ridge` corroborated 0. Sentence files agreed 5. `okapi is not black at butte` was admitted as `okapi\|at\|is not\|black` and stayed `unverified`. The `butte` file was not substituted. Unsupported 2/2 stayed `unverified`. Five duplicates added no witness. `coati` and `fossa` stayed at 1 witness. `civet`, `bilby`, and `kudu` were reconstructed, then contradicted, and the next recall was empty. Reload forwards 0. Reader stayed closed. Consistent 5. Unverified 12. File not rewritten. Not the 0/20 on the original twenty. Step 4 stays open. | `SCOPE_v0.10.134.md` | Training machine. Specification not recorded. |
| `batch` (v0.10.133) | 7/8 exact on the frozen 70,235-parameter file. Affirmative 4/4. Negative 3/4. `okapi is not black at butte` read `okapi\|at\|is not\|black` and was not stored. Unsupported 2/2 stayed `unverified`. Five duplicates added no witness. `coati` and `fossa` stayed at 1 witness and were reconstructed. `civet`, `bilby`, and `kudu` were reconstructed, then contradicted, and the next recall was empty. Reload forwards 0. Reader stayed closed. File not rewritten. Not the 0/20 on the original twenty. Step 4 stays open. | `SCOPE_v0.10.133.md` | Training machine. Specification not recorded. |
| Scale from 10 to 100 to 1,000 to 10,000 cumulative learning, and INT4 | Later; not the current target | `ROADMAP_LOCK.md` |
| Scale the join past 10,000 facts | Pending | `SCOPE_v0.10.32.md` |
| Independent witnesses | A distinct document hash is not an independent witness. Source independence stays false in the rule experiments. | `SCOPE_v0.10.28.md`, `CHANGELOG.md` |
| Deployment targets (v0.10.1) | Not achieved | `SCOPE_v0.10.1.md` |
| Published weights | Published under Apache-2.0 in `weights/` | `README.md`, `MODEL_CARD.md`, `WEIGHTS.md` |
| Public wording (v0.10.111) | Documentation only. No new measurement. The route file is 20/20 on the clause and stem path. The closed-head score stays 1/20. The untouched count stays 16/22. | `SCOPE_v0.10.111.md` |
| Planning specialist, Lawyer brain | Stubs | `MODEL_CARD.md` |

## Open tests

The reader ablation in `SCOPE_v0.10.30.md` changes one variable at a time: A is the measured control; B is more exposure on the same architecture; C is a longer window; D is more selective capacity. B and C have been scored on the 20 paraphrases (see Failures). D has not.

1. **Capacity.** `maslow balance` (v0.10.60) trains one lesson of 8 assertions and 8 negations at 70,235 parameters and at 103,259 parameters (feed-forward width 512), plus a contracted 70,235-parameter candidate trained to match the expanded pointer without span labels. It compares them on a held-out set of 4 assertions and 4 negations whose words are not in the lesson. Always predicting `is` scores 4/8 relation and 0/4 negation on that set. The run has not been pasted from the training machine. The question it answers: does any of the three beat the always-`is` line on that set?
2. **Window.** The 64-byte window test in v0.10.31 reused the last position past 32 and added no weights, and it raised no field total. Whether a window with its own position weights helps is untested.
3. **Rule application.** `oppose` (v0.10.53), which checks `is` against `is not` before the frozen search and again at application, has not been run. `blind` ignored an explicit `is not` in v0.10.52.
4. **Independent witnesses.** A copied file is not counted as a second witness, but source independence stays false: nothing yet establishes that two documents are independent.

A result on any of these, positive or negative, is welcome as an issue or a Discussion. Pull requests are not being accepted yet; see [CONTRIBUTING.md](CONTRIBUTING.md).
