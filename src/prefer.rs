//! v0.10.267. The context row keeps a place above its entity. Only that preference is added.

use crate::clip::banks;
use crate::compiler::{LocalModel, SpanRow, SPAN_NONE_PARAMETERS};
use crate::foundation::{sha256_hex, LEADING_PARAMETERS, LEADING_READER};
use crate::quad::lesson;
use crate::route::OWN_FILE;
use anyhow::{bail, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const STEP: f64 = 0.01;
const BUDGET: f64 = 4.0;
const ITERATIONS: usize = 8;
const SEEDS: [u64; 2] = [211, 223];
const PICKS: [(u64, u32); 2] = [(211, 2000), (223, 1600)];
const WINDOW: usize = 32;
const KINDS: [&str; 4] = ["affirmative unplaced", "affirmative placed", "negative unplaced", "negative placed"];
const PAIRS: &[(&str, &str)] = &[
    ("the civet is gray at butte", "at butte the civet is gray"),
    ("the kudu is not white at gulch", "at gulch the kudu is not white"),
    ("the saiga is dark at ridge", "at ridge the saiga is dark"),
];

struct Item {
    sentence: &'static str,
    gold: String,
}

struct Kept {
    kind: &'static str,
    sentence: String,
    tuple: String,
}

struct Correction {
    anchor: String,
    correction: String,
    tuple: String,
    probe: String,
    role: usize,
}

struct Aside {
    sentence: String,
    tuple: String,
    frame: &'static str,
    both_miss: bool,
    both_hit: bool,
}

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    if sha256_hex(&seated_before) != SEATED_HASH { bail!("the seated file is not the recorded reader") }
    if sha256_hex(&locked_before) != LOCKED_HASH { bail!("the locked checkpoint moved") }
    println!("=== PREFER v0.10.267 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("A gap is the other word order of a reading both seeds already share.");
    println!("Both seeds have to miss that wording, and the miss has to be the same row.");
    println!("The target is that shared reading. It is frozen before either seed is changed.");
    println!("Gold does not choose it. A suite gain does not choose it. The gradients are not averaged.");
    println!("Each sentence is its own loss sign. Only its role row can move. The loss magnitude {STEP} is not the step.");
    println!("Preservation is a hard constraint on the carried reading, the anchors, and the retained rows.");
    println!("A sentence in the evaluation suite is not protected because both poolings agree.");
    println!("A whole corrective tuple is protected only after both poolings acquire it.");
    println!("A field is held earlier. If both poolings already read that field of a frozen corrective tuple, the moving role cannot change it.");
    println!("The seven frozen sentences are checked. A field that does not match is not held.");
    println!("The suite is not one of those sentences. Gold is not an argument of the step.");
    println!("The sixteen retention rows are unchanged. That selection is not this command.");
    println!("A proposed step is checked on the other lesson rows both seeds already read.");
    println!("A row that would change is added. The step is recomputed once.");
    println!("The recomputed step is kept only when those rows still read and the existing acquisition rule holds.");
    println!("The evaluation suite is not in that check.");
    println!("That check is not tightened. The optimizer is not this command.");
    println!("The lesson wording search is not repeated. Those alternates were already read.");
    println!("The corpus is three paraphrases of each frozen tuple. They are not lesson templates.");
    println!("so, yes, and when at. A negative keeps is not. The place and the name stay in the sentence.");
    println!("A sentence already in the lesson, the evaluation suite, or an update input is dropped.");
    println!("The surviving sentences are frozen before either seed is changed.");
    println!("A sentence both seeds miss is the generalization item.");
    println!("Gold does not choose it. A suite gain does not choose it.");
    println!("It is not a loss row. It is not a constraint. It is not in the watch.");
    println!("It is not transfer credit. Acquisition, shared transfer, and retention stay the suite gate.");
    println!("One correction is applied. The other frozen sentences stay in the field check and do not move.");
    println!("Both seeds take that correction or neither does.");
    println!("A step is kept only when both seeds move and both read the frozen target.");
    println!("A seed that does not move restores both. Later corrections still run.");
    println!("A one-sided read restores both. It is not kept. Later corrections still run.");
    println!("A prior suite hit, an anchor, a carried row, or a retained row discards it.");
    println!("Both seeds are restored. Later corrections are not applied.");
    println!("The kept weights are the weights that are scored. A second optimization is not the write.");
    println!("A step that does not move the weights is not kept. It is not a stop.");
    println!("A contradiction is a read that changed. The original read is not a new conflict.");
    println!("Each context sentence is its own step. The three context sentences are not one projection.");
    println!("The place has to beat its entity and the empty slot. Only the context row moves. The suite is not a target.");
    println!("A sentence both poolings already read with a place other than the entity keeps that place above the entity.");
    println!("That hold is the context field. The entity, the operation, and the outcome are not held by it.");
    println!("Gold is not an argument of that hold. Fern recovered under the same preference. Numbat and tapir were not in it.");
    println!("On a context update, the independent placed rows and the independent unplaced rows are read under both poolings.");
    println!("Only the part of the evidence direction that lowers those context margins is removed. It is not added at equal weight.");
    println!("An entity update and an outcome update keep the evidence direction. There is no midpoint search.");
    println!("Acquisition is not a constraint. A finished read is not required before an intermediate move.");
    println!("The proposal is no longer than the room left under the budget {BUDGET}. Scales 1, 0.5, 0.25, and 0.125 of that room.");
    println!("The smallest step that reads the frozen target under both poolings is the one that is kept.");
    println!("A larger exact step is not used. The suite does not choose the step.");
    println!("If no scale reads the target, the largest admissible improvement is kept.");
    println!("An intermediate move is kept only when the protected decisions still read, the move is nonzero, and the worse decoder margin improved.");
    println!("A commit still requires the frozen target under both poolings. The margin has to have improved. The move has to fit the budget.");
    println!("At most {ITERATIONS} iterations. The margin is recomputed after an accepted step.");
    println!("The backbone, the embeddings, the position table, the polarity head, and the none vector are not written.");
    println!("The operation row is not written.");
    println!("Intermediate steps stay in the temporary model. A failed transaction restores the original weights.");
    println!("The untrained control uses the same loop. A kept update and a complete tuple are separate. The comparison is the shared transfer.");
    println!("A solver limitation, no admissible move, a broken decision, a missed acquisition, and a missed transfer are different results.");
    println!("The write runs only when every closure requirement passes.");
    println!("The evidence sentences and the anchors are not transfer credit.");
    println!("Nine tenths is not this command. The hinge is not used. The closure gate is not this mask.");
    println!("trained false. the seated file is not the target.");
    println!("the loss is loss sign. gold is a score. gold is not an argument. the loss magnitude {STEP} is not the step. the move budget is {BUDGET}.");
    println!("no parameter is added. the closure gate is not relaxed.");
    println!("sha256 {}", sha256_hex(&seated_before));
    println!("locked sha256 {}", sha256_hex(&locked_before));
    let (items, lesson_rows) = load()?;
    let eval: BTreeSet<&str> = items.iter().map(|item| item.sentence).collect();
    let texts: Vec<&str> = items.iter().map(|item| item.sentence).collect();
    for (left, right) in PAIRS {
        for sentence in [*left, *right] {
            if sentence.len() > WINDOW { bail!("`{sentence}` does not fit the window") }
            if eval.contains(sentence) { bail!("`{sentence}` is an evaluation sentence") }
        }
    }
    let mut prior_bytes = Vec::new();
    let mut models = Vec::new();
    let mut pick_lines = Vec::new();
    for (seed, step) in PICKS {
        let path = dir.join("maslow_v01202_pick").join(format!("watch-{seed}")).join(format!("watch-{seed}-{step}.safetensors"));
        if !path.is_file() { bail!("the pick file for seed {seed} is not on disk") }
        let model = LocalModel::open_none(&path)?;
        let mut lines = Vec::new();
        for item in &items { lines.push(model.read_tuple(item.sentence)?); }
        pick_lines.push(lines);
    }
    for seed in SEEDS {
        let path = dir.join("maslow_v01227_unseated").join(format!("watch-{seed}.safetensors"));
        if !path.is_file() { bail!("the phase 1 copy for seed {seed} is not on disk") }
        prior_bytes.push(std::fs::read(&path)?);
        let model = LocalModel::open_none(&path)?;
        if model.parameters() != SPAN_NONE_PARAMETERS { bail!("seed {seed} is not the span reader") }
        println!("prefer {seed} unseated digest {}.", model.parameter_digest()?);
        models.push(model);
    }
    let mut base = Vec::new();
    for model in &models {
        let mut lines = Vec::new();
        for item in &items { lines.push(model.read_tuple(item.sentence)?); }
        base.push(lines);
    }
    let mut carried = Vec::new();
    for (index, item) in items.iter().enumerate() {
        let left = &base[0][index];
        let right = &base[1][index];
        if left.0 != left.1 || right.0 != right.1 || left.0 != right.0 { continue; }
        if !grounded(item.sentence, &left.0) || context_kind(&left.0) != "placed" { continue; }
        let moved = pick_lines[0][index].0 != left.0 || pick_lines[0][index].1 != left.1 || pick_lines[1][index].0 != right.0 || pick_lines[1][index].1 != right.1;
        if !moved { continue; }
        println!("prefer carried `{}` `{}`. lesson {}.", item.sentence, left.0, lesson_rows.contains(item.sentence));
        carried.push((item.sentence, left.0.clone()));
    }
    println!("prefer carried rows {}.", carried.len());
    let buckets = retention_candidates(&lesson_rows, &eval);
    for (kind, sentences) in KINDS.iter().zip(&buckets) {
        println!("prefer candidates `{kind}` {}.", sentences.len());
    }
    let kept = freeze_retention(&models, &buckets)?;
    let kinds = kept.iter().map(|row| row.kind).collect::<BTreeSet<_>>().len();
    let mut entities = BTreeMap::<&str, BTreeSet<&str>>::new();
    for row in &kept {
        entities.entry(row.kind).or_default().insert(flips(&row.tuple)[0]);
    }
    for kind in KINDS {
        let count = entities.get(kind).map(BTreeSet::len).unwrap_or(0);
        println!("prefer retained `{kind}` entities {count}.");
    }
    println!("prefer retained kinds {kinds} of 4. rows {}.", kept.len());
    let covered = KINDS.iter().all(|kind| entities.get(kind).map(BTreeSet::len).unwrap_or(0) >= 4);
    if !covered {
        println!("prefer attempted 0. applied 0. written false. phase 2 closed false.");
        return finish(dir, &seated, &locked, &seated_before, &locked_before, false);
    }
    for (left_sentence, right_sentence) in PAIRS {
        for sentence in [*left_sentence, *right_sentence] {
            if lesson_rows.contains(sentence) {
                println!("prefer outside `{sentence}` lesson true.");
                continue;
            }
            let left = models[0].read_tuple(sentence)?;
            let right = models[1].read_tuple(sentence)?;
            println!("prefer outside `{sentence}` 211 mean {} sum {}. 223 mean {} sum {}.", left.0, left.1, right.0, right.1);
        }
    }
    let found = seek(&models, &lesson_rows, &eval)?;
    let mut corrections = Vec::new();
    for row in found {
        if row.role == 0 {
            println!("prefer frozen `{}` `{}` role 0 operation. not in the transaction.", row.anchor, row.correction);
            continue;
        }
        println!("prefer frozen `{}` `{}` `{}` role {} {}.", row.anchor, row.correction, row.tuple, row.role, role_name(row.role));
        corrections.push(row);
    }
    println!("prefer transaction {}.", corrections.len());
    if corrections.is_empty() {
        println!("prefer attempted 0. applied 0. written false. phase 2 closed false.");
        return finish(dir, &seated, &locked, &seated_before, &locked_before, false);
    }
    let mut evidence_sentences = Vec::new();
    let mut anchors = Vec::new();
    let mut probes = Vec::new();
    for row in &corrections {
        evidence_sentences.push(row.correction.as_str());
        anchors.push((row.anchor.as_str(), row.tuple.clone()));
        probes.push(row.probe.clone());
        println!("prefer anchor `{}` `{}`. protected. not a loss row.", row.anchor, row.tuple);
        println!("prefer evidence `{}` `{}`. role {} {}. not averaged.", row.correction, row.tuple, row.role, role_name(row.role));
        println!("prefer probe `{}`. the probe is not a loss row.", row.probe);
    }
    let mut candidate_owned: Vec<String> = Vec::new();
    for (sentence, _) in &carried { candidate_owned.push((*sentence).to_string()); }
    for (sentence, _) in &anchors { candidate_owned.push((*sentence).to_string()); }
    for row in &kept { candidate_owned.push(row.sentence.clone()); }
    let candidates: Vec<&str> = candidate_owned.iter().map(String::as_str).collect();
    let retention: Vec<&str> = kept.iter().map(|row| row.sentence.as_str()).collect();
    println!("prefer preservation candidates {}. evaluation sentences {}. the suite is not a constraint.", candidates.len(), texts.len());
    let mut protected = Vec::new();
    let mut relations = Vec::new();
    let mut protected_seen = BTreeSet::new();
    for (sentence, tuple) in carried.iter().chain(anchors.iter()) {
        if !protected_seen.insert(*sentence) { continue; }
        protected.push(span_row(sentence, tuple));
        relations.push(flips(tuple)[2].to_string());
    }
    for row in &kept {
        if !protected_seen.insert(row.sentence.as_str()) { continue; }
        protected.push(span_row(&row.sentence, &row.tuple));
        relations.push(flips(&row.tuple)[2].to_string());
    }
    println!("prefer protected rows {}. relations {}.", protected.len(), relations.len());
    if relations.len() != protected.len() { bail!("a protected row lost its relation") }
    let mut evals = texts.clone();
    let evidence_at = evals.len();
    evals.extend(evidence_sentences.iter().copied());
    let anchor_at = evals.len();
    evals.extend(anchors.iter().map(|(sentence, _)| *sentence));
    let kept_at = evals.len();
    evals.extend(kept.iter().map(|row| row.sentence.as_str()));
    let probe_at = evals.len();
    evals.extend(probes.iter().map(String::as_str));
    println!("prefer evidence and anchors are not transfer credit.");
    let mut banned = eval.clone();
    for sentence in evidence_sentences.iter().copied() { banned.insert(sentence); }
    for (sentence, _) in &anchors { banned.insert(*sentence); }
    for (sentence, _) in &carried { banned.insert(*sentence); }
    for probe in &probes { banned.insert(probe.as_str()); }
    for row in &kept { banned.insert(row.sentence.as_str()); }
    let aside = build_corpus(&models, &lesson_rows, &eval, &banned, &corrections)?;
    for row in &aside { banned.insert(row.sentence.as_str()); }
    let aside_at = evals.len();
    for row in &aside { evals.push(row.sentence.as_str()); }
    let watch_owned = watch_pool(&models, &lesson_rows, &banned)?;
    let watch: Vec<&str> = watch_owned.iter().map(String::as_str).collect();
    let mut evidence_base = Vec::new();
    for model in &models {
        let mut lines = Vec::new();
        for row in &corrections { lines.push(model.read_tuple(&row.correction)?); }
        evidence_base.push(lines);
    }
    let mut kept_steps: Vec<String> = Vec::new();
    let mut scored_acquired: Vec<(u64, BTreeMap<String, String>)> = vec![(211, BTreeMap::new()), (223, BTreeMap::new())];
    let mut stopped_at: Option<String> = None;
    let mut index = 0usize;
    while index < corrections.len() {
        let active_role = corrections[index].role;
        let active_sentence = corrections[index].correction.clone();
        let frozen = corrections[index].tuple.clone();
        println!("prefer correction {} of {}. `{}` role {} {}. the other frozen sentences do not move.", index + 1, corrections.len(), active_sentence, active_role, role_name(active_role));
        if active_role == 3 {
            println!("prefer context `{active_sentence}`. one sentence. the place beats the entity and the empty slot. not averaged with the other context sentences.");
        }
        let evidence = one_evidence(&corrections[index], &corrections);
        let mut snaps = Vec::new();
        let mut before_digest = Vec::new();
        for model in models.iter() {
            before_digest.push(model.parameter_digest()?);
            snaps.push(model.capture()?);
        }
        let mut step_afters = Vec::new();
        for (seed, model) in SEEDS.iter().zip(models.iter_mut()) {
            let (report, boundaries, views) = if active_role == 3 {
                model.raise_prefer(&evidence, &candidates, BUDGET, ITERATIONS, &evals, false, "prefer", &retention, &watch)?
            } else {
                model.raise_step(&evidence, &candidates, BUDGET, ITERATIONS, &evals, false, "prefer", true, false, false, true, true, &retention, true, &watch)?
            };
            println!("prefer {seed} decision boundaries {}.", boundaries.len());
            for row in &report {
                if row.sentence != active_sentence { continue; }
                println!("prefer {seed} `{}` role {} {} loss {:.6}. intermediate {}. committed {}. acquired {}. solver failure {}. no admissible move {}. preservation failure {}. cumulative {:.4}. margin {:.4} -> {:.4}. evidence mean {} sum {}. {}.", row.sentence, row.role, role_name(row.role), row.loss, row.intermediate, row.committed, row.acquired, row.solver_failure, row.no_admissible, row.preservation_failure, row.cumulative, row.margin_before, row.margin_after, row.mean_line, row.sum_line, row.note);
            }
            step_afters.push(views.into_iter().map(|(_, after)| (after.mean_line, after.sum_line)).collect::<Vec<_>>());
        }
        let mut moved = [false, false];
        let mut exact = [false, false];
        for seed_index in 0..SEEDS.len() {
            moved[seed_index] = models[seed_index].parameter_digest()? != before_digest[seed_index];
            let got = &step_afters[seed_index][evidence_at + index];
            exact[seed_index] = got.0 == frozen && got.1 == frozen;
            println!("prefer {} `{active_sentence}` moved {}. exact {}. mean {} sum {}.", SEEDS[seed_index], moved[seed_index], exact[seed_index], got.0, got.1);
        }
        if !counts_as_kept(moved, exact) {
            for (model, snap) in models.iter_mut().zip(snaps.iter()) { model.revert(snap)?; }
            for (model, digest) in models.iter().zip(before_digest.iter()) {
                if model.parameter_digest()? != *digest { bail!("a discarded correction was not restored") }
            }
            if !moved[0] && !moved[1] {
                println!("prefer `{active_sentence}` not applied. the weights did not move. this is not a kept step.");
            } else if !moved[0] || !moved[1] {
                println!("prefer `{active_sentence}` one seed did not move. both seeds restored. this is not a kept step. later corrections still run.");
            } else {
                println!("prefer `{active_sentence}` not read by both seeds. both seeds restored. this is not a kept step. later corrections still run.");
            }
            index += 1;
            continue;
        }
        let mut broken_any = false;
        for (seed_index, seed) in SEEDS.iter().enumerate() {
            if note_breaks(*seed, &step_afters[seed_index], &base[seed_index], &items, &evidence_sentences, &anchors, anchor_at, &kept, kept_at, &carried, &texts) {
                broken_any = true;
            }
        }
        if broken_any {
            for (model, snap) in models.iter_mut().zip(snaps.iter()) { model.revert(snap)?; }
            for (model, digest) in models.iter().zip(before_digest.iter()) {
                if model.parameter_digest()? != *digest { bail!("a discarded correction was not restored") }
            }
            println!("prefer stopped `{active_sentence}`. both seeds restored. later corrections are not applied.");
            stopped_at = Some(active_sentence);
            break;
        }
        for seed_index in 0..SEEDS.len() {
            scored_acquired[seed_index].1.insert(active_sentence.clone(), frozen.clone());
            let got = &step_afters[seed_index][evidence_at + index];
            println!("prefer {} kept `{active_sentence}` mean {} sum {}.", SEEDS[seed_index], got.0, got.1);
        }
        kept_steps.push(active_sentence);
        index += 1;
    }
    match &stopped_at {
        Some(sentence) => println!("prefer kept {}. stopped at `{sentence}`.", kept_steps.len()),
        None => println!("prefer kept {}. no prior hit moved.", kept_steps.len()),
    }
    let mut afters = Vec::new();
    for model in &models {
        let mut lines = Vec::new();
        for sentence in &evals { lines.push(model.read_tuple(sentence)?); }
        afters.push(lines);
    }
    let mut rejected = false;
    let mut regressions = 0usize;
    let mut gained: Option<BTreeSet<&str>> = None;
    for (seed, (before, after)) in SEEDS.iter().zip(base.iter().zip(&afters)) {
        let mut broken = 0usize;
        let mut fresh_hits = BTreeSet::new();
        for (index, item) in items.iter().enumerate() {
            if evidence_sentences.contains(&item.sentence) || anchors.iter().any(|(sentence, _)| *sentence == item.sentence) { continue; }
            let was = before[index].0 == item.gold && before[index].1 == item.gold;
            let now = after[index].0 == item.gold && after[index].1 == item.gold;
            if was && !now {
                broken += 1;
                regressions += 1;
                rejected = true;
                println!("prefer {seed} break `{}` mean {} -> {}. sum {} -> {}.", item.sentence, before[index].0, after[index].0, before[index].1, after[index].1);
            }
            if !was && now {
                fresh_hits.insert(item.sentence);
                println!("prefer {seed} gained `{}` mean {} sum {}.", item.sentence, after[index].0, after[index].1);
            }
        }
        for (sentence, tuple) in &carried {
            let index = texts.iter().position(|text| text == sentence).unwrap();
            if after[index].0 != *tuple || after[index].1 != *tuple {
                rejected = true;
                println!("prefer {seed} carried `{sentence}` moved. stored `{tuple}`. got mean {} sum {}.", after[index].0, after[index].1);
            }
        }
        println!("prefer {seed} broken {broken}. gained {}.", fresh_hits.len());
        if broken > 0 {
            println!("prefer {seed} suite preservation failure. broken {broken}. a broken decision is not a solver failure.");
        }
        gained = Some(match gained {
            None => fresh_hits,
            Some(shared) => shared.intersection(&fresh_hits).copied().collect(),
        });
    }
    let shared_gain = gained.unwrap_or_default();
    for sentence in &shared_gain { println!("prefer shared gained `{sentence}`."); }
    if shared_gain.is_empty() {
        println!("prefer transfer unsuccessful. there is no shared gain outside the evidence and the anchors.");
        rejected = true;
    }
    let mut aside_hits: Vec<BTreeSet<&str>> = Vec::new();
    for (seed_index, (seed, after)) in SEEDS.iter().zip(&afters).enumerate() {
        for (offset, sentence) in evidence_sentences.iter().enumerate() {
            let tuple = corrections.iter().find(|row| row.correction == *sentence).map(|row| row.tuple.as_str()).unwrap_or("");
            let got = &after[evidence_at + offset];
            println!("prefer {seed} evidence `{sentence}` mean {} sum {}. stored `{tuple}`.", got.0, got.1);
            let prior = &evidence_base[seed_index][offset];
            if changed_conflict(&prior.0, &got.0, tuple) || changed_conflict(&prior.1, &got.1, tuple) {
                rejected = true;
                println!("prefer {seed} evidence `{sentence}` took the contradiction. stored `{tuple}`.");
            }
        }
        for (offset, (sentence, tuple)) in anchors.iter().enumerate() {
            let got = &after[anchor_at + offset];
            if got.0 != *tuple || got.1 != *tuple {
                rejected = true;
                println!("prefer {seed} anchor `{sentence}` moved. stored `{tuple}`. got mean {} sum {}.", got.0, got.1);
            }
            if let Some(row) = corrections.iter().find(|row| row.anchor == *sentence) {
                if conflicts(&row.tuple, &got.0) || conflicts(&row.tuple, &got.1) {
                    rejected = true;
                    println!("prefer {seed} contradiction overwrote `{sentence}`.");
                }
            }
        }
        for (offset, row) in kept.iter().enumerate() {
            let got = &after[kept_at + offset];
            if got.0 != row.tuple || got.1 != row.tuple {
                rejected = true;
                println!("prefer {seed} retained `{}` moved. stored `{}`. got mean {} sum {}.", row.sentence, row.tuple, got.0, got.1);
            }
        }
        for (offset, probe) in probes.iter().enumerate() {
            let got = &after[probe_at + offset];
            println!("prefer {seed} probe `{probe}` mean {}. sum {}. not trained. the stored tuple is not replaced.", got.0, got.1);
        }
        let mut exact = BTreeSet::new();
        for (offset, row) in aside.iter().enumerate() {
            let got = &after[aside_at + offset];
            let hit = got.0 == row.tuple && got.1 == row.tuple;
            if row.both_miss && hit { exact.insert(row.sentence.as_str()); }
            let prior = if row.both_miss { "both miss" } else if row.both_hit { "both read" } else { "one seed" };
            println!("prefer {seed} `{}` frame {}. mean {} sum {}. stored `{}`. prior {prior}. exact {hit}. not a loss. not transfer credit.", row.sentence, row.frame, got.0, got.1, row.tuple);
            if row.both_hit && !hit {
                println!("prefer {seed} lost `{}`. a corpus row is not the suite gate.", row.sentence);
            }
        }
        aside_hits.push(exact);
        for (sentence, tuple) in &carried {
            let index = texts.iter().position(|text| text == sentence).unwrap();
            let got = &after[index];
            if conflicts(tuple, &got.0) || conflicts(tuple, &got.1) {
                rejected = true;
                println!("prefer {seed} contradiction overwrote `{sentence}`. stored `{tuple}`.");
            }
        }
    }
    if aside.is_empty() {
        println!("prefer shared acquired 0. the corpus was empty. the suite gate is unchanged.");
    } else {
        let mut shared_wording = aside_hits.first().cloned().unwrap_or_default();
        for hits in aside_hits.iter().skip(1) {
            shared_wording = shared_wording.intersection(hits).copied().collect();
        }
        let misses = aside.iter().filter(|row| row.both_miss).count();
        println!("prefer both miss {misses}. shared acquired {}.", shared_wording.len());
        for sentence in &shared_wording {
            println!("prefer shared acquired `{sentence}`. not transfer credit. the suite gate is unchanged.");
        }
        if shared_wording.is_empty() {
            println!("prefer shared acquired 0. a corpus sentence is not a suite gain.");
        }
    }
    let mut fresh = LocalModel::untrained_span_none(701)?;
    if fresh.parameters() != SPAN_NONE_PARAMETERS { bail!("the untrained copy is not the span reader") }
    let mut solver = 0usize;
    let mut preservation = 0usize;
    let mut admissible = 0usize;
    let mut short = 0usize;
    let mut committed = 0usize;
    let mut intermediate = 0usize;
    for sentence in &kept_steps {
        let active = corrections.iter().find(|row| row.correction == *sentence).unwrap();
        let evidence = one_evidence(active, &corrections);
        let (report, _, _) = if active.role == 3 {
            fresh.raise_prefer(&evidence, &candidates, BUDGET, ITERATIONS, &evals, false, "prefer", &retention, &watch)?
        } else {
            fresh.raise_step(&evidence, &candidates, BUDGET, ITERATIONS, &evals, false, "prefer", true, false, false, true, true, &retention, true, &watch)?
        };
        for row in &report {
            if row.sentence != active.correction { continue; }
            if row.solver_failure { solver += 1; }
            if row.preservation_failure { preservation += 1; }
            if row.no_admissible { admissible += 1; }
            if row.attempted && !row.acquired { short += 1; }
            if row.committed { committed += 1; }
            intermediate += row.intermediate;
            println!("prefer untrained `{}` role {} {} loss {:.6}. intermediate {}. committed {}. acquired {}. solver failure {}. no admissible move {}. preservation failure {}. cumulative {:.4}. margin {:.4} -> {:.4}. evidence mean {} sum {}. {}.", row.sentence, row.role, role_name(row.role), row.loss, row.intermediate, row.committed, row.acquired, row.solver_failure, row.no_admissible, row.preservation_failure, row.cumulative, row.margin_before, row.margin_after, row.mean_line, row.sum_line, row.note);
        }
    }
    println!("prefer untrained solver limitations {solver}. no admissible move {admissible}. preservation failures {preservation}. acquisition short {short}. committed {committed}. intermediate steps {intermediate}.");
    let mut untrained_match = false;
    if kept_steps.is_empty() {
        println!("prefer untrained comparison established true. a discarded correction is not a shared gain.");
        println!("prefer untrained kept 0. there is no shared gain to compare.");
    } else if intermediate == 0 {
        println!("prefer untrained comparison established false. an attempted update is not an applied update.");
        rejected = true;
    } else {
        println!("prefer untrained comparison established true. acquiring the full tuple is not this comparison.");
        for sentence in &shared_gain {
            let (mean, sum) = fresh.read_tuple(sentence)?;
            let index = texts.iter().position(|text| text == sentence).unwrap();
            let now = mean == items[index].gold && sum == items[index].gold;
            println!("prefer untrained `{sentence}` mean {mean} sum {sum}. matches {now}.");
            if now { untrained_match = true; }
        }
        if shared_gain.is_empty() {
            println!("prefer untrained intermediate {intermediate}. acquired {committed}. there is no shared gain to compare.");
        }
    }
    for row in &aside {
        let (mean, sum) = fresh.read_tuple(&row.sentence)?;
        let hit = mean == row.tuple && sum == row.tuple;
        println!("prefer untrained wording `{}` mean {mean} sum {sum}. stored `{}`. exact {hit}. not the comparison.", row.sentence, row.tuple);
    }
    if untrained_match { rejected = true; }
    if rejected {
        println!("verdict protocol true. shared gains {}. regressions {regressions}. control matched {untrained_match}. written false. reload not published. phase 2 closed false.", shared_gain.len());
        println!("prefer written false. phase 2 closed false.");
        return finish(dir, &seated, &locked, &seated_before, &locked_before, false);
    }
    let folder = dir.join("maslow_v01267_unseated");
    if folder.exists() { bail!("the prefer folder is already on disk") }
    std::fs::create_dir_all(&folder)?;
    let mut reload_failed = false;
    for ((seed, model), before) in SEEDS.iter().zip(models.iter_mut()).zip(&base) {
        let digest = model.parameter_digest()?;
        let expected = scored_acquired.iter().find(|(id, _)| id == seed).map(|(_, rows)| rows).unwrap();
        println!("prefer {seed} write acquired {}. the scored weights are written.", expected.len());
        let dest = folder.join(format!("watch-{seed}.safetensors"));
        model.write_weights(&dest)?;
        let loaded = LocalModel::open_none(&dest)?;
        if loaded.parameter_digest()? != digest {
            println!("prefer {seed} reload digest mismatch.");
            reload_failed = true;
            break;
        }
        for (index, item) in items.iter().enumerate() {
            let (mean, sum) = loaded.read_tuple(item.sentence)?;
            let was = before[index].0 == item.gold && before[index].1 == item.gold;
            let now = mean == item.gold && sum == item.gold;
            if (was || shared_gain.contains(item.sentence)) && !now {
                println!("prefer {seed} reload lost `{}` mean {mean} sum {sum}.", item.sentence);
                reload_failed = true;
            }
            if let Some((_, tuple)) = carried.iter().find(|(sentence, _)| *sentence == item.sentence) {
                if mean != *tuple || sum != *tuple {
                    println!("prefer {seed} reload carried `{}` mean {mean} sum {sum}.", item.sentence);
                    reload_failed = true;
                }
            }
        }
        for (sentence, tuple) in &anchors {
            let (mean, sum) = loaded.read_tuple(sentence)?;
            if mean != *tuple || sum != *tuple {
                println!("prefer {seed} reload anchor `{sentence}` mean {mean} sum {sum}.");
                reload_failed = true;
            }
        }
        for row in &kept {
            let (mean, sum) = loaded.read_tuple(&row.sentence)?;
            if mean != row.tuple || sum != row.tuple {
                println!("prefer {seed} reload retained `{}` mean {mean} sum {sum}.", row.sentence);
                reload_failed = true;
            }
        }
        for (sentence, tuple) in expected {
            let (mean, sum) = loaded.read_tuple(sentence)?;
            if mean != *tuple || sum != *tuple {
                println!("prefer {seed} reload lost correction `{sentence}` mean {mean} sum {sum}.");
                reload_failed = true;
            }
        }
        println!("prefer {seed} reloaded digest {}.", loaded.parameter_digest()?);
    }
    if reload_failed {
        let _ = std::fs::remove_dir_all(&folder);
        println!("verdict protocol true. shared gains {}. regressions 0. control matched false. written false. reload failed true. phase 2 closed false.", shared_gain.len());
        println!("prefer written false. phase 2 closed false.");
        return finish(dir, &seated, &locked, &seated_before, &locked_before, false);
    }
    for (seed, bytes) in SEEDS.iter().zip(&prior_bytes) {
        let path = dir.join("maslow_v01227_unseated").join(format!("watch-{seed}.safetensors"));
        if std::fs::read(&path)? != *bytes { bail!("the phase 1 copy for seed {seed} was overwritten") }
    }
    println!("verdict protocol true. shared gains {}. regressions 0. control matched false. written true. reload checked true. phase 2 closed true.", shared_gain.len());
    println!("prefer written true. phase 2 closed true. PEAK stays seated. the copy is not installed.");
    finish(dir, &seated, &locked, &seated_before, &locked_before, true)
}

fn note_breaks(seed: u64, after: &[(String, String)], before: &[(String, String)], items: &[Item], evidence_sentences: &[&str], anchors: &[(&str, String)], anchor_at: usize, kept: &[Kept], kept_at: usize, carried: &[(&str, String)], texts: &[&str]) -> bool {
    let mut broken = false;
    for (index, item) in items.iter().enumerate() {
        if evidence_sentences.contains(&item.sentence) || anchors.iter().any(|(sentence, _)| *sentence == item.sentence) { continue; }
        let was = before[index].0 == item.gold && before[index].1 == item.gold;
        let now = after[index].0 == item.gold && after[index].1 == item.gold;
        if was && !now {
            broken = true;
            println!("prefer {seed} break `{}` mean {} -> {}. sum {} -> {}.", item.sentence, before[index].0, after[index].0, before[index].1, after[index].1);
        }
    }
    for (offset, (sentence, tuple)) in anchors.iter().enumerate() {
        let got = &after[anchor_at + offset];
        if got.0 != *tuple || got.1 != *tuple {
            broken = true;
            println!("prefer {seed} anchor `{sentence}` moved. stored `{tuple}`. got mean {} sum {}.", got.0, got.1);
        }
    }
    for (offset, row) in kept.iter().enumerate() {
        let got = &after[kept_at + offset];
        if got.0 != row.tuple || got.1 != row.tuple {
            broken = true;
            println!("prefer {seed} retained `{}` moved. stored `{}`. got mean {} sum {}.", row.sentence, row.tuple, got.0, got.1);
        }
    }
    for (sentence, tuple) in carried {
        let index = texts.iter().position(|text| text == sentence).unwrap();
        let got = &after[index];
        if got.0 != *tuple || got.1 != *tuple {
            broken = true;
            println!("prefer {seed} carried `{sentence}` moved. stored `{tuple}`. got mean {} sum {}.", got.0, got.1);
        }
    }
    broken
}

#[cfg(test)]
fn context_evidence(all: &[Correction]) -> Vec<(usize, SpanRow, String)> {
    all.iter().map(|row| {
        let role = if row.role == 3 { 3 } else { 0 };
        (role, span_row(&row.correction, &row.tuple), row.tuple.clone())
    }).collect()
}

fn counts_as_kept(moved: [bool; 2], exact: [bool; 2]) -> bool {
    moved[0] && moved[1] && exact[0] && exact[1]
}

fn changed_conflict(before: &str, after: &str, stored: &str) -> bool {
    after != before && conflicts(stored, after)
}

fn one_evidence(active: &Correction, all: &[Correction]) -> Vec<(usize, SpanRow, String)> {
    let mut evidence = vec![(active.role, span_row(&active.correction, &active.tuple), active.tuple.clone())];
    for row in all {
        if row.correction == active.correction { continue; }
        evidence.push((0, span_row(&row.correction, &row.tuple), row.tuple.clone()));
    }
    evidence
}

fn seek(models: &[LocalModel], lesson_rows: &BTreeSet<String>, eval: &BTreeSet<&str>) -> Result<Vec<Correction>> {
    let mut pool: BTreeSet<String> = lesson_rows.iter().cloned().collect();
    for (left, right) in PAIRS {
        pool.insert((*left).to_string());
        pool.insert((*right).to_string());
    }
    let known: BTreeSet<&str> = PAIRS.iter().flat_map(|(left, right)| [*left, *right]).collect();
    println!("prefer wording pool {}.", pool.len());
    let mut cache = BTreeMap::new();
    let mut hits = Vec::new();
    let mut checked = 0usize;
    for anchor in &pool {
        checked += 1;
        if checked % 400 == 0 {
            println!("prefer wording checked {checked} of {}.", pool.len());
        }
        let Some(gap) = other_wording(anchor) else { continue };
        if gap.len() > WINDOW || anchor.len() > WINDOW { continue; }
        if eval.contains(anchor.as_str()) || eval.contains(gap.as_str()) {
            if known.contains(anchor.as_str()) || known.contains(gap.as_str()) {
                println!("prefer pair `{anchor}` `{gap}` touches the evaluation suite. not evidence.");
            }
            continue;
        }
        let anchor_read = cached_read(models, &mut cache, anchor)?;
        let Some(tuple) = shared_tuple(anchor, &anchor_read) else { continue };
        let gap_read = cached_read(models, &mut cache, &gap)?;
        let loud = known.contains(anchor.as_str()) || known.contains(gap.as_str());
        if !grounded(&gap, &tuple) {
            if loud { println!("prefer pair `{anchor}` `{gap}` words of `{tuple}` are not in the other wording. not admitted."); }
            continue;
        }
        let mut role = None;
        let mut same = true;
        for got in [&gap_read.0, &gap_read.1, &gap_read.2, &gap_read.3] {
            match missed_role(got, &tuple) {
                Some(found) if role.map(|role: usize| role == found).unwrap_or(true) => role = Some(found),
                _ => {
                    same = false;
                    break;
                }
            }
        }
        if !same {
            if loud {
                println!("prefer pair `{anchor}` `{gap}` not the same miss. 211 mean {} sum {}. 223 mean {} sum {}. stored `{tuple}`. not admitted.", gap_read.0, gap_read.1, gap_read.2, gap_read.3);
            }
            continue;
        }
        let Some(role) = role else { continue };
        let probe = oppose(&tuple);
        if probe.len() > WINDOW {
            if loud { println!("prefer probe `{probe}` does not fit the window. not admitted."); }
            continue;
        }
        hits.push(Correction { anchor: anchor.clone(), correction: gap, tuple, probe, role });
    }
    hits.sort_by(|left, right| (&left.anchor, &left.correction).cmp(&(&right.anchor, &right.correction)));
    println!("prefer eligible {}.", hits.len());
    let show = hits.len().min(16);
    for row in hits.iter().take(show) {
        println!("prefer eligible `{}` `{}` `{}` role {} {}.", row.anchor, row.correction, row.tuple, row.role, role_name(row.role));
    }
    if hits.len() > show {
        println!("prefer eligible omitted {}.", hits.len() - show);
    }
    println!("prefer targets frozen {}.", hits.len());
    Ok(hits)
}

fn build_corpus(models: &[LocalModel], lesson_rows: &BTreeSet<String>, eval: &BTreeSet<&str>, banned: &BTreeSet<&str>, corrections: &[Correction]) -> Result<Vec<Aside>> {
    let mut cache = BTreeMap::new();
    let mut held = Vec::new();
    let mut checked = 0usize;
    let mut dropped = 0usize;
    let mut both_miss = 0usize;
    for row in corrections {
        for frame in ["so", "yes", "when"] {
            let Some(sentence) = corpus_sentence(&row.tuple, frame) else {
                println!("prefer drop `{frame}` `{}`. it does not fit the window.", row.tuple);
                dropped += 1;
                continue;
            };
            checked += 1;
            if let Some(reason) = corpus_exclusion(&sentence, lesson_rows, eval, banned) {
                println!("prefer drop `{sentence}` {reason}. not frozen.");
                dropped += 1;
                continue;
            }
            let read = cached_read(models, &mut cache, &sentence)?;
            let left_hit = read.0 == row.tuple && read.1 == row.tuple;
            let right_hit = read.2 == row.tuple && read.3 == row.tuple;
            let miss = !left_hit && !right_hit;
            if miss { both_miss += 1; }
            let prior = if miss { "both miss" } else if left_hit && right_hit { "both read" } else { "one seed" };
            println!("prefer frozen `{sentence}` `{}` frame {frame}. prior {prior}. not a loss. not a constraint. 211 mean {} sum {}. 223 mean {} sum {}.", row.tuple, read.0, read.1, read.2, read.3);
            held.push(Aside { sentence, tuple: row.tuple.clone(), frame, both_miss: miss, both_hit: left_hit && right_hit });
        }
    }
    println!("prefer checked {checked}. dropped {dropped}. frozen {}. both miss {both_miss}. frozen before either seed is changed. not transfer credit.", held.len());
    Ok(held)
}

fn corpus_sentence(tuple: &str, frame: &str) -> Option<String> {
    let [entity, context, relation, outcome] = flips(tuple);
    if entity.is_empty() || context.is_empty() || outcome.is_empty() { return None; }
    let sentence = match (frame, relation) {
        ("so", "is") => format!("so {entity} is {outcome} at {context}"),
        ("so", "is not") => format!("so {entity} is not {outcome} at {context}"),
        ("yes", "is") => format!("yes {entity} is {outcome} at {context}"),
        ("yes", "is not") => format!("yes {entity} is not {outcome} at {context}"),
        ("when", "is") => format!("when at {context} {entity} is {outcome}"),
        ("when", "is not") => format!("when at {context} {entity} is not {outcome}"),
        _ => return None,
    };
    if sentence.len() > WINDOW { None } else { Some(sentence) }
}

fn corpus_exclusion(sentence: &str, lesson_rows: &BTreeSet<String>, eval: &BTreeSet<&str>, banned: &BTreeSet<&str>) -> Option<&'static str> {
    if lesson_rows.contains(sentence) { return Some("in the lesson"); }
    if eval.contains(sentence) { return Some("in the evaluation suite"); }
    if banned.contains(sentence) { return Some("an update input"); }
    None
}

fn cached_read(models: &[LocalModel], cache: &mut BTreeMap<String, (String, String, String, String)>, sentence: &str) -> Result<(String, String, String, String)> {
    if let Some(hit) = cache.get(sentence) {
        return Ok(hit.clone());
    }
    let left = models[0].read_tuple(sentence)?;
    let right = models[1].read_tuple(sentence)?;
    let hit = (left.0, left.1, right.0, right.1);
    cache.insert(sentence.to_string(), hit.clone());
    Ok(hit)
}

fn missed_role(got: &str, want: &str) -> Option<usize> {
    if got == want { return None; }
    let left = flips(got);
    let right = flips(want);
    let mut role = None;
    for (index, row) in [(0usize, 1usize), (1, 3), (2, 0), (3, 4)] {
        if left[index] != right[index] {
            if role.is_some() { return None; }
            role = Some(row);
        }
    }
    role
}

fn role_name(role: usize) -> &'static str {
    match role {
        0 => "operation",
        1 => "entity",
        3 => "context",
        4 => "outcome",
        _ => "unknown",
    }
}

fn other_wording(sentence: &str) -> Option<String> {
    let words: Vec<&str> = sentence.split_whitespace().collect();
    let flipped = flip_words(&words)?;
    let back_words: Vec<&str> = flipped.split_whitespace().collect();
    let back = flip_words(&back_words)?;
    if back != sentence || flipped == sentence { None } else { Some(flipped) }
}

fn flip_words(words: &[&str]) -> Option<String> {
    if words.len() < 4 || words.iter().filter(|word| **word == "is").count() != 1 { return None; }
    if is_prep(words[0]) {
        let is_at = words.iter().position(|word| *word == "is")?;
        if is_at < 2 { return None; }
        let entity = words[is_at - 1];
        if entity == "the" || is_prep(entity) { return None; }
        let mut between = words[1..is_at - 1].to_vec();
        let had_the = between.last().copied() == Some("the");
        if had_the { between.pop(); }
        if between.is_empty() || between.iter().any(|word| is_prep(word) || *word == "the" || *word == "is" || *word == "not") { return None; }
        let (neg, outcome) = outcome_at(words, is_at)?;
        let place = between.join(" ");
        let head = if had_the { format!("the {entity}") } else { entity.to_string() };
        if neg { Some(format!("{head} is not {outcome} {} {place}", words[0])) } else { Some(format!("{head} is {outcome} {} {place}", words[0])) }
    } else {
        let (entity, had_the, rest) = if words[0] == "the" {
            (words.get(1).copied()?, true, words.get(2..)?)
        } else if !is_prep(words[0]) && words[0] != "not" {
            (words[0], false, words.get(1..)?)
        } else {
            return None;
        };
        if rest.first().copied() != Some("is") { return None; }
        let (neg, after) = if rest.get(1).copied() == Some("not") { (true, rest.get(2..)?) } else { (false, rest.get(1..)?) };
        if after.len() < 3 || !is_prep(after[1]) { return None; }
        let outcome = after[0];
        if outcome == "the" || outcome == "not" || is_prep(outcome) { return None; }
        let place_words = &after[2..];
        if place_words.is_empty() || place_words.iter().any(|word| *word == "is" || *word == "not") { return None; }
        let place = place_words.join(" ");
        let prep = after[1];
        let core = if neg { format!("{entity} is not {outcome}") } else { format!("{entity} is {outcome}") };
        if had_the { Some(format!("{prep} {place} the {core}")) } else { Some(format!("{prep} {place} {core}")) }
    }
}

fn outcome_at(words: &[&str], is_at: usize) -> Option<(bool, String)> {
    if words.get(is_at + 1).copied() == Some("not") {
        let outcome = words.get(is_at + 2).copied()?;
        if words.len() != is_at + 3 || outcome == "the" || is_prep(outcome) { return None; }
        Some((true, outcome.to_string()))
    } else {
        let outcome = words.get(is_at + 1).copied()?;
        if words.len() != is_at + 2 || outcome == "not" || outcome == "the" || is_prep(outcome) { return None; }
        Some((false, outcome.to_string()))
    }
}

fn is_prep(word: &str) -> bool { matches!(word, "at" | "during" | "in") }

fn shared_tuple(sentence: &str, read: &(String, String, String, String)) -> Option<String> {
    if read.0 == read.1 && read.2 == read.3 && read.0 == read.2 && grounded(sentence, &read.0) && copula(&read.0) {
        Some(read.0.clone())
    } else {
        None
    }
}

fn finish(dir: &Path, seated: &Path, locked: &Path, seated_before: &[u8], locked_before: &[u8], closed: bool) -> Result<()> {
    if std::fs::read(seated)? != seated_before || std::fs::read(locked)? != locked_before { bail!("a preserved file changed") }
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(seated)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(locked)?));
    if closed {
        println!("PASS: the prefer transaction held. The copy is not a seated reader.");
    } else {
        println!("PASS: the prefer read held. A failed check is not a seated reader.");
    }
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    let _ = dir;
    Ok(())
}

fn watch_pool(models: &[LocalModel], lesson_rows: &BTreeSet<String>, banned: &BTreeSet<&str>) -> Result<Vec<String>> {
    let outside: BTreeSet<&str> = PAIRS.iter().flat_map(|(left, right)| [*left, *right]).collect();
    let mut rows: Vec<&String> = lesson_rows.iter().collect();
    rows.sort_by_key(|sentence| (sample_key(sentence), (*sentence).clone()));
    let mut seen = BTreeSet::new();
    let mut candidates = Vec::new();
    for sentence in rows {
        if sentence.len() > WINDOW || banned.contains(sentence.as_str()) || outside.contains(sentence.as_str()) { continue; }
        let key = format!("{}|{}", sample_key(sentence), preposition(sentence));
        if key.starts_with('|') || !seen.insert(key) { continue; }
        candidates.push(sentence);
    }
    println!("prefer watch candidates {}. the sixteen rows are not in it. the suite is not in it.", candidates.len());
    if candidates.len() > 64 {
        println!("prefer watch candidates passed 64. the pool is not cut.");
    }
    let mut agreed = Vec::new();
    let mut lengths = BTreeMap::<usize, usize>::new();
    for sentence in candidates {
        let left = models[0].read_tuple(sentence)?;
        let right = models[1].read_tuple(sentence)?;
        if left.0 != left.1 || right.0 != right.1 || left.0 != right.0 || !grounded(sentence, &left.0) { continue; }
        *lengths.entry(flips(&left.0)[0].chars().count()).or_insert(0) += 1;
        agreed.push((*sentence).clone());
    }
    let shown = lengths.iter().map(|(length, count)| format!("{length}:{count}")).collect::<Vec<_>>().join(" ");
    println!("prefer watch agreed {}. entity lengths {shown}.", agreed.len());
    Ok(agreed)
}

fn retention_candidates(lesson_rows: &BTreeSet<String>, eval: &BTreeSet<&str>) -> [Vec<String>; 4] {
    let mut buckets = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut seen = [BTreeSet::new(), BTreeSet::new(), BTreeSet::new(), BTreeSet::new()];
    let mut prep_count = [BTreeMap::new(), BTreeMap::new(), BTreeMap::new(), BTreeMap::new()];
    let outside: BTreeSet<&str> = PAIRS.iter().flat_map(|(left, right)| [*left, *right]).collect();
    let mut rows: Vec<&String> = lesson_rows.iter().collect();
    rows.sort_by_key(|sentence| (sample_key(sentence), (*sentence).clone()));
    for sentence in rows {
        if sentence.len() > WINDOW || eval.contains(sentence.as_str()) || outside.contains(sentence.as_str()) { continue; }
        let negative = sentence.split_whitespace().any(|word| word == "not");
        let prep = preposition(sentence);
        let placed = prep != "none";
        let index = match (negative, placed) {
            (false, false) => 0,
            (false, true) => 1,
            (true, false) => 2,
            (true, true) => 3,
        };
        let key = format!("{}|{prep}", sample_key(sentence));
        if key.starts_with('|') || !seen[index].insert(key) { continue; }
        let count = prep_count[index].get(prep).copied().unwrap_or(0);
        if placed && count >= 6 { continue; }
        if buckets[index].len() >= 16 { continue; }
        buckets[index].push(sentence.clone());
        *prep_count[index].entry(prep).or_insert(0) += 1;
    }
    buckets
}

fn freeze_retention(models: &[LocalModel], buckets: &[Vec<String>; 4]) -> Result<Vec<Kept>> {
    let mut kept = Vec::new();
    for (kind, sentences) in KINDS.iter().zip(buckets) {
        let mut stable = Vec::new();
        for sentence in sentences {
            let left = models[0].read_tuple(sentence)?;
            let right = models[1].read_tuple(sentence)?;
            if left.0 != left.1 || right.0 != right.1 || left.0 != right.0 || !grounded(sentence, &left.0) { continue; }
            let relation = flips(&left.0)[2];
            let placed = context_kind(&left.0) == "placed";
            let matches = match *kind {
                "affirmative unplaced" => relation == "is" && !placed,
                "affirmative placed" => relation == "is" && placed,
                "negative unplaced" => relation == "is not" && !placed,
                "negative placed" => relation == "is not" && placed,
                _ => false,
            };
            if matches { stable.push((sentence.clone(), left.0)); }
        }
        let mut used_entity = BTreeSet::new();
        let mut used_prep: BTreeMap<&str, i32> = BTreeMap::new();
        while used_entity.len() < 4 {
            let mut choice: Option<(String, String)> = None;
            let mut best_count = i32::MAX;
            for (sentence, tuple) in &stable {
                let entity = flips(tuple)[0];
                if used_entity.contains(entity) { continue; }
                let prep = preposition(sentence);
                let count = used_prep.get(prep).copied().unwrap_or(0);
                if choice.is_none() || count < best_count || (count == best_count && sentence.as_str() < choice.as_ref().unwrap().0.as_str()) {
                    best_count = count;
                    choice = Some((sentence.clone(), tuple.clone()));
                }
            }
            let Some((sentence, tuple)) = choice else { break };
            let entity = flips(&tuple)[0].to_string();
            let prep = preposition(&sentence);
            println!("prefer retained `{kind}` `{sentence}` `{tuple}` entity `{entity}`.");
            kept.push(Kept { kind, sentence, tuple });
            used_entity.insert(entity);
            *used_prep.entry(prep).or_insert(0) += 1;
        }
        if used_entity.len() < 4 {
            println!("prefer retained `{kind}` entities {}.", used_entity.len());
        }
    }
    Ok(kept)
}

fn sample_key(sentence: &str) -> String {
    const SKIP: &[&str] = &["the", "a", "an", "at", "during", "in", "is", "not", "by", "while", "looks", "how"];
    sentence.split_whitespace().find(|word| !SKIP.contains(word)).unwrap_or("").to_string()
}

fn preposition(sentence: &str) -> &'static str {
    if sentence.split_whitespace().any(|word| word == "during") { "during" }
    else if sentence.split_whitespace().any(|word| word == "in") { "in" }
    else if sentence.split_whitespace().any(|word| word == "at") { "at" }
    else { "none" }
}

fn span_row(sentence: &str, tuple: &str) -> SpanRow {
    let [entity, context, _, outcome] = flips(tuple);
    SpanRow { sentence: sentence.to_string(), entity: entity.to_string(), context: context.to_string(), outcome: outcome.to_string() }
}

fn oppose(tuple: &str) -> String {
    let [entity, context, relation, outcome] = flips(tuple);
    if relation == "is" { format!("{entity} is not {outcome} at {context}") } else { format!("{entity} is {outcome} at {context}") }
}

fn conflicts(stored: &str, got: &str) -> bool {
    let [entity, context, relation, outcome] = flips(stored);
    let [got_entity, got_context, got_relation, got_outcome] = flips(got);
    if entity.is_empty() || outcome.is_empty() || got_entity != entity || got_context != context { return false; }
    if outcome != got_outcome { return relation == "is" && got_relation == "is"; }
    (relation == "is" && got_relation == "is not") || (relation == "is not" && got_relation == "is")
}

fn copula(tuple: &str) -> bool { matches!(flips(tuple)[2], "is" | "is not") }

fn context_kind(tuple: &str) -> &'static str {
    if flips(tuple)[1].is_empty() { "absent" } else { "placed" }
}

fn load() -> Result<(Vec<Item>, BTreeSet<String>)> {
    let (diverse, anchors) = lesson(130)?;
    let mut lesson_rows = BTreeSet::new();
    for row in diverse.iter().chain(anchors.iter()) { lesson_rows.insert(row.sentence.clone()); }
    let mut items = Vec::new();
    let mut seen = BTreeSet::new();
    for (_, bank) in banks() {
        for (sentence, gold) in bank {
            if !seen.insert(sentence) { bail!("`{sentence}` is in two suites") }
            items.push(Item { sentence, gold });
        }
    }
    if items.len() != 70 { bail!("the suite is not 70 sentences") }
    Ok((items, lesson_rows))
}

fn grounded(sentence: &str, tuple: &str) -> bool {
    let [entity, context, relation, outcome] = flips(tuple);
    if entity.is_empty() || outcome.is_empty() || !has_word(sentence, entity) || !has_word(sentence, outcome) { return false; }
    if !context.is_empty() && !has_word(sentence, context) { return false; }
    match relation {
        "is" => has_word(sentence, "is"),
        "is not" => has_word(sentence, "is") && has_word(sentence, "not"),
        _ => false,
    }
}

fn has_word(sentence: &str, word: &str) -> bool {
    let bytes = sentence.as_bytes();
    let mut from = 0usize;
    while let Some(found) = sentence[from..].find(word) {
        let start = from + found;
        let end = start + word.len();
        let before = start == 0 || !bytes[start - 1].is_ascii_alphabetic();
        let after = end == bytes.len() || !bytes[end].is_ascii_alphabetic();
        if before && after { return true; }
        from = start + 1;
    }
    false
}

fn flips(line: &str) -> [&str; 4] {
    let mut parts = line.split('|');
    [parts.next().unwrap_or(""), parts.next().unwrap_or(""), parts.next().unwrap_or(""), parts.next().unwrap_or("")]
}

#[cfg(test)]
mod wording {
    use super::other_wording;

    #[test]
    fn flips_both_ways() {
        let pairs = [
            ("at butte the civet is gray", "the civet is gray at butte"),
            ("the saiga is dark at ridge", "at ridge the saiga is dark"),
            ("at gulch the kudu is not white", "the kudu is not white at gulch"),
            ("during aits the burl is not pale", "the burl is not pale during aits"),
            ("agar is blue at balder", "at balder agar is blue"),
            ("agar is not black at balder", "at balder agar is not black"),
            ("at glen oak the tree is green", "the tree is green at glen oak"),
        ];
        for (left, right) in pairs {
            assert_eq!(other_wording(left).as_deref(), Some(right), "{left}");
            assert_eq!(other_wording(right).as_deref(), Some(left), "{right}");
        }
        assert_eq!(other_wording("during eyre the kris is gray").as_deref(), Some("the kris is gray during eyre"));
        assert_ne!(other_wording("kris is gray at eyre").as_deref(), Some("during eyre the kris is gray"));
        assert!(other_wording("agar is blue").is_none());
        let samples = [
            "so kris is gray at eyre",
            "yes kris is gray at eyre",
            "when at eyre kris is gray",
            "so bole is not orange at minn",
            "yes leek is dark at gorsebank",
            "when at gorsebank leek is dark",
            "when at minn bole is not orange",
        ];
        for sentence in samples {
            assert!(sentence.len() <= 32, "{sentence}");
            assert!(other_wording(sentence).is_none(), "{sentence}");
        }
        let (diverse, anchors) = crate::quad::lesson(130).expect("lesson");
        let lesson: std::collections::BTreeSet<&str> = diverse.iter().chain(anchors.iter()).map(|row| row.sentence.as_str()).collect();
        for sentence in samples {
            assert!(!lesson.contains(sentence), "{sentence} is in the lesson");
        }
        assert!(other_wording("grass is not blue during the day").is_none());
        assert!(super::conflicts("grass|aits|is not|dark", "grass|aits|is|dark"));
        assert!(super::conflicts("grass|aits|is|dark", "grass|aits|is|blue"));
        assert!(!super::conflicts("grass|aits|is|dark", "grass|aits|is not|blue"));
        assert!(!super::conflicts("grass|aits|is not|dark", "grass|fjeld|is|dark"));
        assert!(!super::conflicts("grass|aits|is not|dark", "grass is dark at aits"));
        assert!(!super::changed_conflict("leek|gorsebank|is|leek", "leek|gorsebank|is|leek", "leek|gorsebank|is|dark"));
        assert!(super::changed_conflict("leek|gorsebank|is|dark", "leek|gorsebank|is|leek", "leek|gorsebank|is|dark"));
        assert!(super::counts_as_kept([true, true], [true, true]));
        assert!(!super::counts_as_kept([true, false], [true, true]));
        assert!(!super::counts_as_kept([true, true], [true, false]));
        assert!(!super::counts_as_kept([false, false], [false, false]));
        let rows = vec![
            super::Correction { anchor: "a".to_string(), correction: "at eyre kris is gray".to_string(), tuple: "kris|eyre|is|gray".to_string(), probe: String::new(), role: 3 },
            super::Correction { anchor: "b".to_string(), correction: "at aits grass is not dark".to_string(), tuple: "grass|aits|is not|dark".to_string(), probe: String::new(), role: 4 },
        ];
        let evidence = super::context_evidence(&rows);
        assert_eq!(evidence[0].0, 3);
        assert_eq!(evidence[1].0, 0);
        let rows = vec![
            super::Correction { anchor: "a".to_string(), correction: "at eyre kris is gray".to_string(), tuple: "kris|eyre|is|gray".to_string(), probe: String::new(), role: 3 },
            super::Correction { anchor: "b".to_string(), correction: "at balder the sky is dark".to_string(), tuple: "sky|balder|is|dark".to_string(), probe: String::new(), role: 1 },
        ];
        let evidence = super::one_evidence(&rows[0], &rows);
        assert_eq!(evidence.len(), 2);
        assert_eq!(evidence[0].0, 3);
        assert_eq!(evidence[1].0, 0);
        assert_eq!(evidence[1].1.sentence, "at balder the sky is dark");
    }

    #[test]
    #[ignore]
    fn diag_phase2_live() {
        use super::*;
        let dir = Path::new(".");
        let (items, lesson_rows) = load().unwrap();
        let eval: BTreeSet<&str> = items.iter().map(|i| i.sentence).collect();
        let texts: Vec<&str> = items.iter().map(|i| i.sentence).collect();
        let mut m211 = LocalModel::open_none(&dir.join("maslow_v01227_unseated/watch-211.safetensors")).unwrap();
        let mut m223 = LocalModel::open_none(&dir.join("maslow_v01227_unseated/watch-223.safetensors")).unwrap();
        let base1: Vec<(String, String)> = items.iter().map(|i| m211.read_tuple(i.sentence).unwrap()).collect();
        let base2: Vec<(String, String)> = items.iter().map(|i| m223.read_tuple(i.sentence).unwrap()).collect();
        let nouns = ["bison", "otter", "lemur", "panda", "viper", "heron", "moose", "gecko", "finch", "robin", "badger", "walrus", "marmot"];
        let places = ["cairn", "knoll", "scree", "glade", "bluff", "ridge", "butte", "gulch"];
        let colors = ["pale", "gray", "dark", "blue", "green", "white"];
        let mut found = Vec::new();
        for &n in &nouns {
            for &p in &places {
                for &c in &colors {
                    let a = format!("during {p} the {n} is {c}");
                    let g = format!("{n} is {c} at {p}");
                    if a.len() > 32 || g.len() > 32 || eval.contains(a.as_str()) || eval.contains(g.as_str()) || lesson_rows.contains(&a) || lesson_rows.contains(&g) { continue; }
                    let (m1, s1) = m211.read_tuple(&a).unwrap();
                    let (m2, s2) = m223.read_tuple(&a).unwrap();
                    if m1 != s1 || m2 != s2 || m1 != m2 || !grounded(&a, &m1) || !copula(&m1) { continue; }
                    let (gm1, gs1) = m211.read_tuple(&g).unwrap();
                    let (gm2, gs2) = m223.read_tuple(&g).unwrap();
                    if missed_role(&gm1, &m1) == Some(3) && missed_role(&gs1, &m1) == Some(3) && missed_role(&gm2, &m1) == Some(3) && missed_role(&gs2, &m1) == Some(3) {
                        if gm1.split('|').nth(1) == Some(n) && gm2.split('|').nth(1) == Some(n) {
                            println!("BOTH_COPY `{a}` -> `{g}` `{m1}` | 211=`{gm1}` 223=`{gm2}`");
                            found.push((a, g, m1));
                            break;
                        }
                    }
                }
                if found.len() >= 6 { break; }
            }
            if found.len() >= 6 { break; }
        }
        if !found.is_empty() {
            let refs = [
                LocalModel::open_none(&dir.join("maslow_v01227_unseated/watch-211.safetensors")).unwrap(),
                LocalModel::open_none(&dir.join("maslow_v01227_unseated/watch-223.safetensors")).unwrap(),
            ];
            let kept = freeze_retention(&refs, &retention_candidates(&lesson_rows, &eval)).unwrap();
            let mut co: Vec<String> = found.iter().map(|(a, _, _)| a.clone()).collect();
            for k in &kept { co.push(k.sentence.clone()); }
            let cands: Vec<&str> = co.iter().map(String::as_str).collect();
            let ret: Vec<&str> = kept.iter().map(|k| k.sentence.as_str()).collect();
            let mut banned = eval.clone();
            for (a, g, _) in &found { banned.insert(a.as_str()); banned.insert(g.as_str()); }
            for k in &kept { banned.insert(k.sentence.as_str()); }
            let wo = watch_pool(&refs, &lesson_rows, &banned).unwrap();
            let watch: Vec<&str> = wo.iter().map(String::as_str).collect();
            let ev: Vec<(usize, SpanRow, String)> = found.iter().map(|(_, g, t)| (3usize, span_row(g, t), t.clone())).collect();
            let (r1, _, v1) = m211.raise_joint(&ev, &cands, BUDGET, ITERATIONS, &texts, false, "j211", &ret, &watch).unwrap();
            let (r2, _, v2) = m223.raise_joint(&ev, &cands, BUDGET, ITERATIONS, &texts, false, "j223", &ret, &watch).unwrap();
            let (mut g1, mut g2, mut b1, mut b2) = (BTreeSet::new(), BTreeSet::new(), 0usize, 0usize);
            for (i, it) in items.iter().enumerate() {
                let (w1, n1) = (base1[i].0 == it.gold && base1[i].1 == it.gold, v1[i].1.mean_line == it.gold && v1[i].1.sum_line == it.gold);
                let (w2, n2) = (base2[i].0 == it.gold && base2[i].1 == it.gold, v2[i].1.mean_line == it.gold && v2[i].1.sum_line == it.gold);
                if w1 && !n1 { b1 += 1; println!("211 BREAK `{}` {}->{}", it.sentence, base1[i].0, v1[i].1.mean_line); }
                if !w1 && n1 { g1.insert(it.sentence); }
                if w2 && !n2 { b2 += 1; println!("223 BREAK `{}` {}->{}", it.sentence, base2[i].0, v2[i].1.mean_line); }
                if !w2 && n2 { g2.insert(it.sentence); }
            }
            let shared: Vec<&str> = g1.intersection(&g2).copied().collect();
            println!("JOINT {} pairs: 211(c={} b={b1} g={:?}) 223(c={} b={b2} g={:?}) SHARED={:?}", found.len(), r1.iter().filter(|r| r.committed).count(), g1, r2.iter().filter(|r| r.committed).count(), g2, shared);
            let mut fresh = LocalModel::untrained_span_none(701).unwrap();
            let (rf, _, vf) = fresh.raise_joint(&ev, &cands, BUDGET, ITERATIONS, &texts, false, "ju", &ret, &watch).unwrap();
            println!("UNTRAINED comm={} inter={}", rf.iter().filter(|r| r.committed).count(), rf.iter().map(|r| r.intermediate).sum::<usize>());
            for s in &shared {
                let i = texts.iter().position(|t| t == s).unwrap();
                println!("UNTRAINED `{s}`: `{}` / `{}`", vf[i].1.mean_line, vf[i].1.sum_line);
            }
        }
    }
}
