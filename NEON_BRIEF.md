# NEON_BRIEF: Maslow neural acquisition

Prepared Dec 26, 2026 for Gemini 4 Neon, working in Cline.
Source staged here: https://github.com/thatREAguy/Maslow, branch main, commit `0da618cf37a7938fe7fdb9345eed826294fc4483` ("Record the span run. The seated file was not written.", committed Dec 24, 2026, 7:37 PM ET).
This folder is a source archive, not a git checkout. There is no .git folder.

Every number below is copied from a repo file, and the file is named next to it. If something could not be confirmed from the repo, it is marked **unconfirmed**.

## 1. What Maslow is

Maslow is a small research model written in Rust with Hugging Face Candle. It pairs a transformer that reads a sentence into five typed fields with a grammar and fact ledger that retain, recall and refuse (README.md, "What Maslow is").
The transformer named there has 70,235 parameters and a 32-byte window, and it is trained from scratch in this repository (README.md). A separate language file, `weights/maslow_language.safetensors`, has 84,800 parameters and is "not the seated reader" (README.md, "Open weights").
Answers come from the ledger. The neural reader only proposes, and Maslow refuses when evidence conflicts or a fact is missing (README.md).
Maslow is a model. Do not call it a kernel.

## 2. What "neural acquisition" means in this codebase

The repo does not use the exact phrase "neural acquisition problem" as a heading. It uses two related names:

1. **Roadmap step 4, "Unify neural acquisition and structural retention"** (ROADMAP_LOCK.md, "Order" table). Step 4 was about the reader itself producing the fields, and those readings then being retained by evidence.
2. **Phase 2, "Evidence-derived acquisition"** (SCOPE_v0.10.221.md). This is the current open research target. ROADMAP_LOCK.md says: "The current research target is the three phases in `SCOPE_v0.10.221.md`."

Status of step 4, as the repo records it:
- ROADMAP_LOCK.md: "`close4` closed step 4 on the bare eight. The original twenty stay open." And: "A later row that says step 4 stays open is that command's own record. It is not the current status."
- The close is recorded in `archive/STEP4_v0.10.166.txt`: "step 4 closed true."
- BENCHMARKS.md, "Not run, not started, or not achieved", still lists: "Step 4: unify neural acquisition and structural retention | The four frozen rows stay failed." ROADMAP_LOCK.md says of those four rows: "The four rows above stay failed. They are not rewritten by the next command."
- README.md known-limitations text says both "step 4 closed true" and, in later sentences of the same passage, "Step 4 stays open", and ends with "The four frozen step-4 rows stay failed." The roadmap lock is the later statement of current status.

So the live bottleneck is **Phase 2, evidence-derived acquisition**, which is still open, and after it Phase 3, autonomous learning, which has not started.

### The three phases (SCOPE_v0.10.221.md)

- **Phase 1, shared learning.** Gold may be supplied for one labeled source. Closes only when, among other checks, at least two of seeds 199, 211 and 223 gain the same named sentence, every tuple that was already a both-hit stays a both-hit, and the seated file hash is unchanged. Recorded as met by `ray` v0.10.226 for `bintur is dark at fjeld`. "Nothing was seated."
- **Phase 2, evidence-derived acquisition.** "The gold tuple is not an input to the loss." The update "has to come from evidence the run can show: a stored tuple and a new observation that agrees or conflicts." It closes only when all of these are true, on the unseated copy, with PEAK's hash unchanged:
  1. The loss does not receive the gold entity, context, relation, or outcome.
  2. The phase 1 preservation test still passes after the weights are left in place, not restored.
  3. At least one sentence that was not the evidence string becomes a new both-hit on two seeds.
  4. A contradiction does not overwrite the stored tuple.
  5. An untrained copy given the same evidence does not reproduce the new both-hit.
- **Phase 3, autonomous learning.** Starts only after phase 2 is closed. No gold tuple is supplied.

A "both-hit" means "the mean tuple and the sum tuple" (SCOPE_v0.10.221.md). "A protocol PASS does not close a phase. A programmed repair does not count as a hit."

## 3. What is failing or limited right now

Current status line, repeated in CHANGELOG.md for v0.10.270 and in SCOPE_v0.10.270.md: **"Phase 2 is not closed. Phase 3 has not started. PEAK stays seated."**

The repeated failure pattern in the phase 2 runs (CHANGELOG.md, v0.10.247 through v0.10.267): an update can make the evidence sentence itself read correctly on one or both seeds, but either no new sentence outside the evidence becomes a both-hit on both seeds ("Shared acquired 0", "Transfer unsuccessful", "Shared gained 0"), or the update breaks tuples that were already correct, or both. When a prior hit broke, the seeds were restored, so nothing was kept.

Latest recorded runs, quoted from CHANGELOG.md and the scope files:

| Version | Command | Recorded result (quoted or closely copied) | Source |
|---|---|---|---|
| v0.10.270 | `span` | "A window of four neighbors scored during-front 90.7% and during-with-the 78.7%. The loss was the place, empty on 17.2%. Attention on each side scored during-with-the 95.3% and bare 59.3%. `the` was not in training." "Neither score is a suite gain. Nothing was written." | CHANGELOG.md, SCOPE_v0.10.270.md |
| v0.10.269 | `omit` | "The starved choice requested 0 bare sentences and scored bare 15.2%. The schedule requested 11 and scored bare 56.7%, with place-first 91.9%." Neighbor reader on exchanged names: "place-first 99.7% and during 35.3%". | CHANGELOG.md, SCOPE_v0.10.269.md |
| v0.10.268 | `scene` | "Choosing the scene scored place-first 95.0% and during 85.3%, and bare 27.2%. Four views raised bare to 46.0% and lowered during to 82.4%. Shuffled sensors scored place-first 2.8%." | CHANGELOG.md, SCOPE_v0.10.268.md |
| v0.10.267 | `prefer` | "Seed 211 held 61 places. Seed 223 held 66. ... Broken 0. Gained 0. Shared acquired 0." SCOPE_v0.10.267.md: "The hold blocks the destructive context step on seed 211. It does not give both seeds the same new reading." | CHANGELOG.md, SCOPE_v0.10.267.md |
| v0.10.266 | `sole` | "Both seeds read `kris\|eyre\|is\|gray`. Seed 211 broke `numbat` and `tapir`. Both seeds were restored. ... Shared acquired 0." | CHANGELOG.md |
| v0.10.264 | `halt` | "Kris alone was acquired by both seeds and broke `numbat` and `tapir` on seed 211. Both seeds were restored." | CHANGELOG.md |
| v0.10.263 | `corpus` | "Frozen 21. Dropped 0. Both missed 11. Shared acquired 0. ... Seed 211 broke `numbat` and `tapir` and gained 0. Seed 223 broke 0 and gained 0." | CHANGELOG.md |
| v0.10.253 | `held` | "The suite broke 7 and gained 1 on seed 211, and broke 5 and gained 0 on seed 223." | CHANGELOG.md |

The last three commands (`scene`, `omit`, `span`) say in their source headers: "This is not the seated reader. It cannot close Phase 2." (`src/scene.rs`, `src/omit.rs`, `src/span.rs`, lines 2 or 3). They are separate small simulators studying why the context reading fails, not updates to the reader.

Other recorded limits that bear on the reader (README.md, "Known limitations"; BENCHMARKS.md, "Failures and negative results"):
- Unseen paraphrase score **1/20** (BENCHMARKS.md, v0.10.28). README.md: "The closed-head score on the route paraphrases stays 1 of 20."
- "`route` on the seated file scored the original twenty at 0/20" (README.md).
- Pointer misses: on `blue stays on the day sky`, the entity role attended to `stays` rather than `sky`; the operation role did not select `not` (README.md, citing SCOPE_v0.10.31.md).
- ROADMAP_LOCK.md: "The remaining challenge is that generalization. It is not another pass of this lifecycle on known successful readings."

GitHub state at staging time (read-only check, Dec 26, 2026):
- No open issues. All 15 listed items are closed pull requests.
- The latest 100 GitHub Actions CI runs all concluded success, including the run on commit 0da618c. So the cargo test suite passes; the open problem is a research gate, not a failing `cargo test`. **Unconfirmed:** whether any of the 562 older runs failed (only the latest 100 were checked).

## 4. What has already been tried

From commit messages on main and CHANGELOG.md, newest first. Each run left the seated file unwritten.

- v0.10.270 `span`: a span reader that attends to the words on each side instead of storing a neighbor offset.
- v0.10.269 `omit`: a simulator that can leave a place unsaid; a schedule that removes and restores the mention.
- v0.10.268 `scene`: a two-head simulator that learns actor and setting apart.
- v0.10.267 `prefer`: hold a place above its entity on the context row.
- v0.10.266 `sole`: keep a correction only when both seeds read it.
- v0.10.265 `locus`: apply the context corrections as one bounded step.
- v0.10.264 `halt`: apply one correction and stop if a prior hit moves.
- v0.10.263 `corpus`: freeze a paraphrase corpus outside the lesson; compare typed claims instead of probe text.
- v0.10.262 `unseen`: set aside one unseen wording of each frozen tuple. "Held 0."
- v0.10.261 `flip`: recompute a step when a shared lesson row would flip.
- v0.10.260 `reach`: stop cutting the retention pool at sixteen.
- v0.10.259 `cover`: choose retention rows by length and the weakest context margin.
- v0.10.258 `calm`: remove only the context part that lowers retention margins.
- v0.10.257 `field`: hold a matching field before the whole tuple is acquired.
- v0.10.256 `steer`: steer the step with the retention gaps.
- v0.10.255 `refine`, v0.10.254 `least`: keep shorter exact steps.
- v0.10.253 `held`: score the suite without freezing its predictions.
- v0.10.252 `raise`, v0.10.251 `accrue`, v0.10.250 `defeat`, v0.10.249 `trial`, v0.10.248 `each`, v0.10.247 `group`: constrained update attempts. Several recorded "projection-infeasible" rows.

Constraints the repo sets on any fix (ROADMAP_LOCK.md "Constraints", SCOPE_v0.10.221.md): no unnecessary neural parameter is added; an unvalidated reader is not promoted; a programmed repair does not count as a hit; historical benchmarks are not rewritten; PEAK stays seated.

## 5. Where the code is

| What | Path |
|---|---|
| Phase 2 definition and closing checks | `SCOPE_v0.10.221.md` |
| Current status summary | `ROADMAP_LOCK.md` (top paragraph and "Next milestone"), `CHANGELOG.md` (top entries), `BENCHMARKS.md` rows for v0.10.239 to v0.10.270 |
| Step 4 close record | `archive/STEP4_v0.10.166.txt` |
| Command dispatch (about 200 subcommands) | `src/main.rs` |
| `phase1` (v0.10.222) | `src/phase1.rs` |
| `ray` (v0.10.226, met the phase 1 closer) | `src/ray.rs` |
| `evidence` (v0.10.227, writes the unseated phase 1 copy) | `src/evidence.rs` |
| `phase2` (v0.10.239, "One phase 2 transaction. The targets are frozen. Gold is not an argument.") | `src/phase2.rs` |
| Later phase 2 attempts | `src/held.rs`, `src/least.rs`, `src/refine.rs`, `src/steer.rs`, `src/field.rs`, `src/calm.rs`, `src/cover.rs`, `src/reach.rs`, `src/flip.rs`, `src/unseen.rs`, `src/corpus.rs`, `src/halt.rs`, `src/locus.rs`, `src/sole.rs`, `src/prefer.rs`, and others named after each command |
| Latest simulators | `src/scene.rs`, `src/omit.rs`, `src/span.rs` |
| `acquire` (v0.10.20 acquisition protocol) and checkpoint lookup | `src/acquire.rs` |
| Restart tests for acquisition | `tests/acquire_restart.rs` |
| Per-version records | `SCOPE_v0.10.221.md` through `SCOPE_v0.10.270.md` |
| Published weights | `weights/` (five files) |

`src/keys.rs` is a repo module for the `keys` command (BENCHMARKS.md lists a `keys` v0.10.153 run about attention key and value). It was not opened while staging.

## 6. How to build and test

Rust 1.85 or later (Cargo.toml). On this Windows machine, cargo 1.100.1 and rustc 1.100.1 are installed.

From `C:\Users\elija\cline-test\Maslow`:

```
cargo build --release --locked
cargo test --release --locked -- --test-threads=1
```

The test line is the CI command (BENCHMARKS.md, "Reproduction"; `.github/workflows/ci.yml`).

Run a command with, for example:

```
cargo run --release --locked -- span
```

Notes on running the research commands:
- Commands look for weight files in the current working directory, not inside `weights\` (WEIGHTS.md). `phase2` and `prefer` check that `maslow_v01119_own.safetensors` in the working directory has the seated hash `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30` (`src/phase2.rs`, `src/prefer.rs`). WEIGHTS.md says the seated reader is `weights/maslow_v01166_seated.safetensors` (that hash), and that `weights\maslow_v01119_own.safetensors` is the older file with different bytes. So the seated file would have to be placed under the name `maslow_v01119_own.safetensors` in the working directory. Do this only as a copy inside this folder, and never overwrite anything in `weights\`.
- The locked checkpoint `maslow_v0947_00910001_val.safetensors` is also looked up in the working directory (`src/acquire.rs`, `find_checkpoint`).
- `prefer` stops with "the pick file for seed ... is not on disk" or "the phase 1 copy for seed ... is not on disk" if the folders `maslow_v01202_pick` and `maslow_v01227_unseated` are missing (`src/prefer.rs`). Those generated folders are not in this archive. **Unconfirmed:** the exact chain of earlier commands needed to regenerate them here, and whether the phase 2 commands reproduce the recorded training-machine numbers on this Legion.
- `span`, `omit` and `scene` only read the seated file if it is present, to check it was not written (`src/span.rs`).
- Most results from v0.10.32 onward were recorded on the training machine, and their sources are the scope files, not CI (BENCHMARKS.md).

## 7. Rules for this work

- Work only inside `C:\Users\elija\cline-test\Maslow`.
- Do not use git, do not push, and do not touch the repository online.
- Do not change the files in `weights\`.
- Do not invent, estimate or round numbers. Report only numbers printed by a run or written in a repo file, and name the source.
- A passing protocol is not a closed phase. Judge any proposed fix against the five phase 2 closing checks in section 2.
