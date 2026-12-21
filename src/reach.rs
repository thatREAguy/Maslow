//! v0.10.260. The retention pool is the whole lesson. The kept set is still four of each kind.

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

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    if sha256_hex(&seated_before) != SEATED_HASH { bail!("the seated file is not the recorded reader") }
    if sha256_hex(&locked_before) != LOCKED_HASH { bail!("the locked checkpoint moved") }
    println!("=== REACH v0.10.260 ===");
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
    println!("The kept set is still four rows of each polarity and placement.");
    println!("The pool is not cut at 16, and a preposition is not cut at 6. Both of those cuts were alphabetical.");
    println!("Within a kind, a new entity length is taken before a repeated length. The weakest context margin is first.");
    println!("A tied margin keeps the longer entity. The sentence length is not the entity length.");
    println!("The evaluation suite, the evidence, the anchors, the probes, and the carried reading are not candidates.");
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
        println!("reach {seed} unseated digest {}.", model.parameter_digest()?);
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
        println!("reach carried `{}` `{}`. lesson {}.", item.sentence, left.0, lesson_rows.contains(item.sentence));
        carried.push((item.sentence, left.0.clone()));
    }
    println!("reach carried rows {}.", carried.len());
    let buckets = retention_candidates(&lesson_rows, &eval);
    for (kind, sentences) in KINDS.iter().zip(&buckets) {
        println!("reach candidates `{kind}` {}. first-word lengths {}.", sentences.len(), word_lengths(sentences));
        if sentences.len() > 64 {
            println!("reach candidates `{kind}` passed 64. the bucket is not cut.");
        }
    }
    for (left_sentence, right_sentence) in PAIRS {
        for sentence in [*left_sentence, *right_sentence] {
            if lesson_rows.contains(sentence) {
                println!("reach outside `{sentence}` lesson true.");
                continue;
            }
            let left = models[0].read_tuple(sentence)?;
            let right = models[1].read_tuple(sentence)?;
            println!("reach outside `{sentence}` 211 mean {} sum {}. 223 mean {} sum {}.", left.0, left.1, right.0, right.1);
        }
    }
    let found = seek(&models, &lesson_rows, &eval)?;
    let mut corrections = Vec::new();
    for row in found {
        if row.role == 0 {
            println!("reach frozen `{}` `{}` role 0 operation. not in the transaction.", row.anchor, row.correction);
            continue;
        }
        println!("reach frozen `{}` `{}` `{}` role {} {}.", row.anchor, row.correction, row.tuple, row.role, role_name(row.role));
        corrections.push(row);
    }
    println!("reach transaction {}.", corrections.len());
    if corrections.is_empty() {
        println!("reach attempted 0. applied 0. written false. phase 2 closed false.");
        return finish(dir, &seated, &locked, &seated_before, &locked_before, false);
    }
    let mut evidence_sentences = Vec::new();
    let mut anchors = Vec::new();
    let mut probes = Vec::new();
    let mut ordered = Vec::new();
    for row in &corrections {
        ordered.push((row.role, span_row(&row.correction, &row.tuple), row.tuple.clone()));
        evidence_sentences.push(row.correction.as_str());
        anchors.push((row.anchor.as_str(), row.tuple.clone()));
        probes.push(row.probe.clone());
        println!("reach anchor `{}` `{}`. protected. not a loss row.", row.anchor, row.tuple);
        println!("reach evidence `{}` `{}`. role {} {}. not averaged.", row.correction, row.tuple, row.role, role_name(row.role));
        println!("reach probe `{}`. the probe is not a loss row.", row.probe);
    }
    let mut banned = eval.clone();
    for sentence in evidence_sentences.iter().copied().chain(anchors.iter().map(|(sentence, _)| *sentence)).chain(probes.iter().map(String::as_str)).chain(carried.iter().map(|(sentence, _)| *sentence)) {
        banned.insert(sentence);
    }
    let kept = freeze_retention(&models, &buckets, &banned)?;
    let kinds = kept.iter().map(|row| row.kind).collect::<BTreeSet<_>>().len();
    let mut entities = BTreeMap::<&str, BTreeSet<&str>>::new();
    for row in &kept {
        entities.entry(row.kind).or_default().insert(reachs(&row.tuple)[0]);
    }
    for kind in KINDS {
        let count = entities.get(kind).map(BTreeSet::len).unwrap_or(0);
        println!("reach retained `{kind}` entities {count}.");
    }
    println!("reach retained kinds {kinds} of 4. rows {}.", kept.len());
    let reached = KINDS.iter().all(|kind| entities.get(kind).map(BTreeSet::len).unwrap_or(0) >= 4);
    if !reached {
        println!("reach attempted 0. applied 0. written false. phase 2 closed false.");
        return finish(dir, &seated, &locked, &seated_before, &locked_before, false);
    }
    let mut candidate_owned: Vec<String> = Vec::new();
    for (sentence, _) in &carried { candidate_owned.push((*sentence).to_string()); }
    for (sentence, _) in &anchors { candidate_owned.push((*sentence).to_string()); }
    for row in &kept { candidate_owned.push(row.sentence.clone()); }
    let candidates: Vec<&str> = candidate_owned.iter().map(String::as_str).collect();
    let retention: Vec<&str> = kept.iter().map(|row| row.sentence.as_str()).collect();
    println!("reach preservation candidates {}. evaluation sentences {}. the suite is not a constraint.", candidates.len(), texts.len());
    let mut protected = Vec::new();
    let mut relations = Vec::new();
    let mut protected_seen = BTreeSet::new();
    for (sentence, tuple) in carried.iter().chain(anchors.iter()) {
        if !protected_seen.insert(*sentence) { continue; }
        protected.push(span_row(sentence, tuple));
        relations.push(reachs(tuple)[2].to_string());
    }
    for row in &kept {
        if !protected_seen.insert(row.sentence.as_str()) { continue; }
        protected.push(span_row(&row.sentence, &row.tuple));
        relations.push(reachs(&row.tuple)[2].to_string());
    }
    println!("reach protected rows {}. relations {}.", protected.len(), relations.len());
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
    println!("reach evidence and anchors are not transfer credit.");
    let mut afters = Vec::new();
    for (seed, model) in SEEDS.iter().zip(models.iter_mut()) {
        let digest = model.parameter_digest()?;
        let (report, boundaries, views) = model.raise_step(&ordered, &candidates, BUDGET, ITERATIONS, &evals, true, "reach", true, false, false, true, true, &retention, false, &[])?;
        if model.parameter_digest()? != digest { bail!("seed {seed} was not restored") }
        afters.push(views.into_iter().map(|(_, after)| (after.mean_line, after.sum_line)).collect::<Vec<_>>());
        println!("reach {seed} decision boundaries {}.", boundaries.len());
        let mut solver = 0usize;
        let mut preservation = 0usize;
        let mut admissible = 0usize;
        let mut short = 0usize;
        let mut committed = 0usize;
        let mut intermediate = 0usize;
        for row in &report {
            if row.solver_failure { solver += 1; }
            if row.preservation_failure { preservation += 1; }
            if row.no_admissible { admissible += 1; }
            if row.attempted && !row.acquired { short += 1; }
            if row.committed { committed += 1; }
            intermediate += row.intermediate;
            println!("reach {seed} `{}` role {} {} loss {:.6}. intermediate {}. committed {}. acquired {}. solver failure {}. no admissible move {}. preservation failure {}. cumulative {:.4}. margin {:.4} -> {:.4}. evidence mean {} sum {}. {}.", row.sentence, row.role, role_name(row.role), row.loss, row.intermediate, row.committed, row.acquired, row.solver_failure, row.no_admissible, row.preservation_failure, row.cumulative, row.margin_before, row.margin_after, row.mean_line, row.sum_line, row.note);
        }
        println!("reach {seed} solver limitations {solver}. no admissible move {admissible}. preservation failures {preservation}. acquisition short {short}. committed {committed}. intermediate steps {intermediate}.");
    }
    let mut rejected = false;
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
                rejected = true;
                println!("reach {seed} break `{}` mean {} -> {}. sum {} -> {}.", item.sentence, before[index].0, after[index].0, before[index].1, after[index].1);
            }
            if !was && now {
                fresh_hits.insert(item.sentence);
                println!("reach {seed} gained `{}` mean {} sum {}.", item.sentence, after[index].0, after[index].1);
            }
        }
        for (sentence, tuple) in &carried {
            let index = texts.iter().position(|text| text == sentence).unwrap();
            if after[index].0 != *tuple || after[index].1 != *tuple {
                rejected = true;
                println!("reach {seed} carried `{sentence}` moved. stored `{tuple}`. got mean {} sum {}.", after[index].0, after[index].1);
            }
        }
        println!("reach {seed} broken {broken}. gained {}.", fresh_hits.len());
        if broken > 0 {
            println!("reach {seed} suite preservation failure. broken {broken}. a broken decision is not a solver failure.");
        }
        gained = Some(match gained {
            None => fresh_hits,
            Some(shared) => shared.intersection(&fresh_hits).copied().collect(),
        });
    }
    let shared_gain = gained.unwrap_or_default();
    for sentence in &shared_gain { println!("reach shared gained `{sentence}`."); }
    if shared_gain.is_empty() {
        println!("reach transfer unsuccessful. there is no shared gain outside the evidence and the anchors.");
        rejected = true;
    }
    for (seed, after) in SEEDS.iter().zip(&afters) {
        for (offset, sentence) in evidence_sentences.iter().enumerate() {
            let tuple = corrections.iter().find(|row| row.correction == *sentence).map(|row| row.tuple.as_str()).unwrap_or("");
            let probe = corrections.iter().find(|row| row.correction == *sentence).map(|row| row.probe.as_str()).unwrap_or("");
            let got = &after[evidence_at + offset];
            println!("reach {seed} evidence `{sentence}` mean {} sum {}. stored `{tuple}`.", got.0, got.1);
            if got.0 == probe || got.1 == probe {
                rejected = true;
                println!("reach {seed} evidence `{sentence}` took the contradiction.");
            }
        }
        for (offset, (sentence, tuple)) in anchors.iter().enumerate() {
            let got = &after[anchor_at + offset];
            if got.0 != *tuple || got.1 != *tuple {
                rejected = true;
                println!("reach {seed} anchor `{sentence}` moved. stored `{tuple}`. got mean {} sum {}.", got.0, got.1);
            }
            if let Some(row) = corrections.iter().find(|row| row.anchor == *sentence) {
                if got.0 == row.probe || got.1 == row.probe {
                    rejected = true;
                    println!("reach {seed} contradiction overwrote `{sentence}`.");
                }
            }
        }
        for (offset, row) in kept.iter().enumerate() {
            let got = &after[kept_at + offset];
            if got.0 != row.tuple || got.1 != row.tuple {
                rejected = true;
                println!("reach {seed} retained `{}` moved. stored `{}`. got mean {} sum {}.", row.sentence, row.tuple, got.0, got.1);
            }
        }
        for (offset, probe) in probes.iter().enumerate() {
            let got = &after[probe_at + offset];
            println!("reach {seed} probe `{probe}` mean {}. sum {}. not trained. the stored tuple is not replaced.", got.0, got.1);
        }
        for (sentence, tuple) in &carried {
            let index = texts.iter().position(|text| text == sentence).unwrap();
            let got = &after[index];
            if probes.iter().any(|probe| got.0 == *probe || got.1 == *probe) {
                rejected = true;
                println!("reach {seed} contradiction overwrote `{sentence}`. stored `{tuple}`.");
            }
        }
    }
    let mut fresh = LocalModel::untrained_span_none(701)?;
    if fresh.parameters() != SPAN_NONE_PARAMETERS { bail!("the untrained copy is not the span reader") }
    let (report, _boundaries, fresh_views) = fresh.raise_step(&ordered, &candidates, BUDGET, ITERATIONS, &texts, true, "reach", true, false, false, true, true, &retention, false, &[])?;
    let mut solver = 0usize;
    let mut preservation = 0usize;
    let mut admissible = 0usize;
    let mut short = 0usize;
    let mut committed = 0usize;
    let mut intermediate = 0usize;
    for row in &report {
        if row.solver_failure { solver += 1; }
        if row.preservation_failure { preservation += 1; }
        if row.no_admissible { admissible += 1; }
        if row.attempted && !row.acquired { short += 1; }
        if row.committed { committed += 1; }
        intermediate += row.intermediate;
        println!("reach untrained `{}` role {} {} loss {:.6}. intermediate {}. committed {}. acquired {}. solver failure {}. no admissible move {}. preservation failure {}. cumulative {:.4}. margin {:.4} -> {:.4}. evidence mean {} sum {}. {}.", row.sentence, row.role, role_name(row.role), row.loss, row.intermediate, row.committed, row.acquired, row.solver_failure, row.no_admissible, row.preservation_failure, row.cumulative, row.margin_before, row.margin_after, row.mean_line, row.sum_line, row.note);
    }
    println!("reach untrained solver limitations {solver}. no admissible move {admissible}. preservation failures {preservation}. acquisition short {short}. committed {committed}. intermediate steps {intermediate}.");
    let mut untrained_match = false;
    if intermediate == 0 {
        println!("reach untrained comparison established false. an attempted update is not an applied update.");
        rejected = true;
    } else {
        println!("reach untrained comparison established true. acquiring the full tuple is not this comparison.");
        for sentence in &shared_gain {
            let index = texts.iter().position(|text| text == sentence).unwrap();
            let now = fresh_views[index].1.mean_line == items[index].gold && fresh_views[index].1.sum_line == items[index].gold;
            println!("reach untrained `{sentence}` mean {} sum {}. matches {now}.", fresh_views[index].1.mean_line, fresh_views[index].1.sum_line);
            if now { untrained_match = true; }
        }
        if shared_gain.is_empty() {
            println!("reach untrained intermediate {intermediate}. acquired {committed}. there is no shared gain to compare.");
        }
    }
    if untrained_match { rejected = true; }
    if rejected {
        println!("reach written false. phase 2 closed false.");
        return finish(dir, &seated, &locked, &seated_before, &locked_before, false);
    }
    let folder = dir.join("maslow_v01260_unseated");
    if folder.exists() { bail!("the reach folder is already on disk") }
    std::fs::create_dir_all(&folder)?;
    let mut reload_failed = false;
    for ((seed, model), before) in SEEDS.iter().zip(models.iter_mut()).zip(&base) {
        let digest = model.parameter_digest()?;
        let (_report, _boundaries, _) = model.raise_step(&ordered, &candidates, BUDGET, ITERATIONS, &[], false, "reach", true, false, false, true, true, &retention, false, &[])?;
        let intermediate: usize = _report.iter().map(|row| row.intermediate).sum();
        let committed = _report.iter().filter(|row| row.committed).count();
        println!("reach {seed} write intermediate {intermediate}. committed {committed}.");
        if intermediate == 0 && committed == 0 {
            let _ = std::fs::remove_dir_all(&folder);
            bail!("seed {seed} had no kept step");
        }
        if model.parameter_digest()? == digest { bail!("seed {seed} did not keep the step") }
        let dest = folder.join(format!("watch-{seed}.safetensors"));
        model.write_weights(&dest)?;
        let loaded = LocalModel::open_none(&dest)?;
        if loaded.parameter_digest()? != model.parameter_digest()? {
            println!("reach {seed} reload digest mismatch.");
            reload_failed = true;
            break;
        }
        for (index, item) in items.iter().enumerate() {
            let (mean, sum) = loaded.read_tuple(item.sentence)?;
            let was = before[index].0 == item.gold && before[index].1 == item.gold;
            let now = mean == item.gold && sum == item.gold;
            if (was || shared_gain.contains(item.sentence)) && !now {
                println!("reach {seed} reload lost `{}` mean {mean} sum {sum}.", item.sentence);
                reload_failed = true;
            }
            if let Some((_, tuple)) = carried.iter().find(|(sentence, _)| *sentence == item.sentence) {
                if mean != *tuple || sum != *tuple {
                    println!("reach {seed} reload carried `{}` mean {mean} sum {sum}.", item.sentence);
                    reload_failed = true;
                }
            }
        }
        for (sentence, tuple) in &anchors {
            let (mean, sum) = loaded.read_tuple(sentence)?;
            if mean != *tuple || sum != *tuple {
                println!("reach {seed} reload anchor `{sentence}` mean {mean} sum {sum}.");
                reload_failed = true;
            }
        }
        for row in &kept {
            let (mean, sum) = loaded.read_tuple(&row.sentence)?;
            if mean != row.tuple || sum != row.tuple {
                println!("reach {seed} reload retained `{}` mean {mean} sum {sum}.", row.sentence);
                reload_failed = true;
            }
        }
        println!("reach {seed} reloaded digest {}.", loaded.parameter_digest()?);
    }
    if reload_failed {
        let _ = std::fs::remove_dir_all(&folder);
        println!("reach written false. phase 2 closed false.");
        return finish(dir, &seated, &locked, &seated_before, &locked_before, false);
    }
    for (seed, bytes) in SEEDS.iter().zip(&prior_bytes) {
        let path = dir.join("maslow_v01227_unseated").join(format!("watch-{seed}.safetensors"));
        if std::fs::read(&path)? != *bytes { bail!("the phase 1 copy for seed {seed} was overwritten") }
    }
    println!("reach written true. phase 2 closed true. PEAK stays seated. the copy is not installed.");
    finish(dir, &seated, &locked, &seated_before, &locked_before, true)
}

fn seek(models: &[LocalModel], lesson_rows: &BTreeSet<String>, eval: &BTreeSet<&str>) -> Result<Vec<Correction>> {
    let mut pool: BTreeSet<String> = lesson_rows.iter().cloned().collect();
    for (left, right) in PAIRS {
        pool.insert((*left).to_string());
        pool.insert((*right).to_string());
    }
    let known: BTreeSet<&str> = PAIRS.iter().flat_map(|(left, right)| [*left, *right]).collect();
    println!("reach wording pool {}.", pool.len());
    let mut cache = BTreeMap::new();
    let mut hits = Vec::new();
    let mut checked = 0usize;
    for anchor in &pool {
        checked += 1;
        if checked % 400 == 0 {
            println!("reach wording checked {checked} of {}.", pool.len());
        }
        let Some(gap) = other_wording(anchor) else { continue };
        if gap.len() > WINDOW || anchor.len() > WINDOW { continue; }
        if eval.contains(anchor.as_str()) || eval.contains(gap.as_str()) {
            if known.contains(anchor.as_str()) || known.contains(gap.as_str()) {
                println!("reach pair `{anchor}` `{gap}` touches the evaluation suite. not evidence.");
            }
            continue;
        }
        let anchor_read = cached_read(models, &mut cache, anchor)?;
        let Some(tuple) = shared_tuple(anchor, &anchor_read) else { continue };
        let gap_read = cached_read(models, &mut cache, &gap)?;
        let loud = known.contains(anchor.as_str()) || known.contains(gap.as_str());
        if !grounded(&gap, &tuple) {
            if loud { println!("reach pair `{anchor}` `{gap}` words of `{tuple}` are not in the other wording. not admitted."); }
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
                println!("reach pair `{anchor}` `{gap}` not the same miss. 211 mean {} sum {}. 223 mean {} sum {}. stored `{tuple}`. not admitted.", gap_read.0, gap_read.1, gap_read.2, gap_read.3);
            }
            continue;
        }
        let Some(role) = role else { continue };
        let probe = oppose(&tuple);
        if probe.len() > WINDOW {
            if loud { println!("reach probe `{probe}` does not fit the window. not admitted."); }
            continue;
        }
        hits.push(Correction { anchor: anchor.clone(), correction: gap, tuple, probe, role });
    }
    hits.sort_by(|left, right| (&left.anchor, &left.correction).cmp(&(&right.anchor, &right.correction)));
    println!("reach eligible {}.", hits.len());
    let show = hits.len().min(16);
    for row in hits.iter().take(show) {
        println!("reach eligible `{}` `{}` `{}` role {} {}.", row.anchor, row.correction, row.tuple, row.role, role_name(row.role));
    }
    if hits.len() > show {
        println!("reach eligible omitted {}.", hits.len() - show);
    }
    println!("reach targets frozen {}.", hits.len());
    Ok(hits)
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
    let left = reachs(got);
    let right = reachs(want);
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
        println!("PASS: the reach transaction held. The copy is not a seated reader.");
    } else {
        println!("PASS: the reach read held. A failed check is not a seated reader.");
    }
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    let _ = dir;
    Ok(())
}

fn retention_candidates(lesson_rows: &BTreeSet<String>, eval: &BTreeSet<&str>) -> [Vec<String>; 4] {
    let mut buckets = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut seen = [BTreeSet::new(), BTreeSet::new(), BTreeSet::new(), BTreeSet::new()];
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
        buckets[index].push(sentence.clone());
    }
    buckets
}

fn freeze_retention(models: &[LocalModel], buckets: &[Vec<String>; 4], banned: &BTreeSet<&str>) -> Result<Vec<Kept>> {
    let mut kept = Vec::new();
    for (kind, sentences) in KINDS.iter().zip(buckets) {
        let mut best: BTreeMap<String, (String, String, f32, usize)> = BTreeMap::new();
        let mut skipped = 0usize;
        for sentence in sentences {
            if banned.contains(sentence.as_str()) {
                skipped += 1;
                continue;
            }
            let left = models[0].read_tuple(sentence)?;
            let right = models[1].read_tuple(sentence)?;
            if left.0 != left.1 || right.0 != right.1 || left.0 != right.0 || !grounded(sentence, &left.0) { continue; }
            let relation = reachs(&left.0)[2];
            let placed = context_kind(&left.0) == "placed";
            let matches = match *kind {
                "affirmative unplaced" => relation == "is" && !placed,
                "affirmative placed" => relation == "is" && placed,
                "negative unplaced" => relation == "is not" && !placed,
                "negative placed" => relation == "is not" && placed,
                _ => false,
            };
            if !matches { continue; }
            let Some(left_margin) = models[0].context_margin(sentence, &left.0)? else { continue };
            let Some(right_margin) = models[1].context_margin(sentence, &left.0)? else { continue };
            let margin = left_margin.min(right_margin);
            let entity = reachs(&left.0)[0].to_string();
            let length = entity.chars().count();
            let replace = match best.get(&entity) {
                None => true,
                Some((prior, _, prior_margin, _)) => margin < *prior_margin || (margin == *prior_margin && sentence.as_str() < prior.as_str()),
            };
            if replace { best.insert(entity, (sentence.clone(), left.0, margin, length)); }
        }
        let mut pool: Vec<(String, String, String, f32, usize)> = best.into_iter().map(|(entity, (sentence, tuple, margin, length))| (sentence, tuple, entity, margin, length)).collect();
        let mut length_count = BTreeMap::<usize, usize>::new();
        for item in &pool { *length_count.entry(item.4).or_insert(0) += 1; }
        let lengths = length_count.iter().map(|(length, count)| format!("{length}:{count}")).collect::<Vec<_>>().join(" ");
        println!("reach pool `{kind}` entities {}. lengths {lengths}.", pool.len());
        pool.sort_by(|left, right| left.3.total_cmp(&right.3).then_with(|| right.4.cmp(&left.4)).then_with(|| left.0.cmp(&right.0)));
        let mut used_length = BTreeSet::new();
        let mut used_entity = BTreeSet::new();
        let mut picked = Vec::new();
        for item in &pool {
            if picked.len() == 4 { break; }
            if used_length.contains(&item.4) { continue; }
            picked.push(item.clone());
            used_length.insert(item.4);
            used_entity.insert(item.2.clone());
        }
        for item in &pool {
            if picked.len() == 4 { break; }
            if used_entity.contains(&item.2) { continue; }
            picked.push(item.clone());
            used_entity.insert(item.2.clone());
        }
        println!("reach retained `{kind}` skipped {skipped}. distinct lengths {}.", used_length.len());
        for (sentence, tuple, entity, margin, length) in &picked {
            println!("reach retained `{kind}` `{sentence}` `{tuple}` entity `{entity}` length {length} context margin {margin:.4}.");
            kept.push(Kept { kind, sentence: sentence.clone(), tuple: tuple.clone() });
        }
        if picked.len() < 4 {
            println!("reach retained `{kind}` entities {}.", picked.len());
        }
    }
    Ok(kept)
}

fn word_lengths(sentences: &[String]) -> String {
    let mut counts = BTreeMap::<usize, usize>::new();
    for sentence in sentences {
        *counts.entry(sample_key(sentence).chars().count()).or_insert(0) += 1;
    }
    counts.iter().map(|(length, count)| format!("{length}:{count}")).collect::<Vec<_>>().join(" ")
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
    let [entity, context, _, outcome] = reachs(tuple);
    SpanRow { sentence: sentence.to_string(), entity: entity.to_string(), context: context.to_string(), outcome: outcome.to_string() }
}

fn oppose(tuple: &str) -> String {
    let [entity, context, relation, outcome] = reachs(tuple);
    if relation == "is" { format!("{entity} is not {outcome} at {context}") } else { format!("{entity} is {outcome} at {context}") }
}

fn copula(tuple: &str) -> bool { matches!(reachs(tuple)[2], "is" | "is not") }

fn context_kind(tuple: &str) -> &'static str {
    if reachs(tuple)[1].is_empty() { "absent" } else { "placed" }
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
    let [entity, context, relation, outcome] = reachs(tuple);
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

fn reachs(line: &str) -> [&str; 4] {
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
        assert!(other_wording("agar is blue").is_none());
        assert!(other_wording("grass is not blue during the day").is_none());
    }
}
