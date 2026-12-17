//! v0.10.239. One phase 2 transaction. The targets are frozen. Gold is not an argument.
//! The file is written only when every locked check passes.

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
const SEEDS: [u64; 2] = [211, 223];

struct Item {
    sentence: &'static str,
    gold: String,
}

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    if sha256_hex(&seated_before) != SEATED_HASH { bail!("the seated file is not the recorded reader") }
    if sha256_hex(&locked_before) != LOCKED_HASH { bail!("the locked checkpoint moved") }
    println!("=== PHASE2 v0.10.239 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("One transaction. The targets stay frozen. A check that fails restores the step.");
    println!("trained false. the seated file is not the target.");
    println!("the loss is loss sign. gold is not an argument. magnitude {STEP}. this is the bound. a larger magnitude is not tried.");
    println!("an absence row is not stepped with a placed row.");
    println!("sha256 {}", sha256_hex(&seated_before));
    println!("locked sha256 {}", sha256_hex(&locked_before));
    let (items, lesson_rows) = load()?;
    let texts: Vec<&str> = items.iter().map(|item| item.sentence).collect();
    let mut prior_bytes = Vec::new();
    let mut models = Vec::new();
    for seed in SEEDS {
        let path = dir.join("maslow_v01227_unseated").join(format!("watch-{seed}.safetensors"));
        if !path.is_file() { bail!("the phase 1 copy for seed {seed} is not on disk. this command does not train it") }
        let bytes = std::fs::read(&path)?;
        let model = LocalModel::open_none(&path)?;
        if model.parameters() != SPAN_NONE_PARAMETERS { bail!("seed {seed} is not the span reader") }
        println!("phase2 {seed} unseated digest {}.", model.parameter_digest()?);
        prior_bytes.push(bytes);
        models.push(model);
    }
    let mut base: Vec<Vec<(String, String)>> = Vec::new();
    for model in &models {
        let mut lines = Vec::new();
        for item in &items {
            lines.push(model.read_tuple(item.sentence)?);
        }
        base.push(lines);
    }
    let groups = shared_groups(&base, &items);
    println!("phase2 shared groups {}.", groups.len());
    let mut placed = Vec::new();
    for (tuple, members) in &groups {
        let kind = context_kind(tuple);
        println!("phase2 shared `{tuple}` members {}. context {kind}.", members.len());
        if kind == "placed" { placed.push((tuple.clone(), members.clone())); }
    }
    if placed.len() != 1 {
        println!("phase2 admissible placed groups {}. this command does not choose. written false. phase 2 closed false.", placed.len());
        finish(dir, &seated, &locked, &seated_before, &locked_before, false)?;
        return Ok(());
    }
    let (tuple, members) = &placed[0];
    let [entity, context, relation, outcome] = fields(tuple);
    if relation != "is" && relation != "is not" {
        bail!("the admitted relation is not a copula");
    }
    let rows: Vec<SpanRow> = members.iter().map(|sentence| SpanRow {
        sentence: (*sentence).to_string(),
        entity: entity.to_string(),
        context: context.to_string(),
        outcome: outcome.to_string(),
    }).collect();
    for row in &rows {
        println!("phase2 frozen `{sentence}` `{entity}|{context}|{relation}|{outcome}`. lesson {lesson}.", sentence = row.sentence, lesson = lesson_rows.contains(&row.sentence));
    }
    let probe = if relation == "is" {
        format!("{entity} is not {outcome} at {context}")
    } else {
        format!("{entity} is {outcome} at {context}")
    };
    println!("phase2 probe `{probe}`. the probe is not a loss row.");
    let mut evals = texts.clone();
    evals.push(probe.as_str());
    let mut afters = Vec::new();
    let mut losses = Vec::new();
    for (seed, model) in SEEDS.iter().zip(models.iter_mut()) {
        let digest = model.parameter_digest()?;
        let (loss, views) = model.frozen_step(&rows, STEP, &evals, true)?;
        if model.parameter_digest()? != digest { bail!("seed {seed} was not restored after the probe") }
        losses.push(loss);
        afters.push(views.into_iter().map(|(_, after)| (after.mean_line, after.sum_line)).collect::<Vec<_>>());
        let evidence_held = members.iter().all(|sentence| {
            let index = texts.iter().position(|text| text == sentence).unwrap();
            afters.last().unwrap()[index].0 == *tuple && afters.last().unwrap()[index].1 == *tuple
        });
        let probe_after = afters.last().unwrap().last().unwrap();
        let adopted = conflicts(tuple, &probe_after.0) || conflicts(tuple, &probe_after.1);
        println!("phase2 {seed} loss {loss:.6}. evidence held {evidence_held}.");
        println!("phase2 {seed} probe mean {}. sum {}. adopted {adopted}. not trained. the stored tuple is not replaced.", probe_after.0, probe_after.1);
    }
    let mut gained: Option<BTreeSet<&str>> = None;
    let mut rejected = false;
    for (seed, (before, after)) in SEEDS.iter().zip(base.iter().zip(&afters)) {
        let mut broken = 0usize;
        let mut fresh_hits = BTreeSet::new();
        for (index, item) in items.iter().enumerate() {
            let was = before[index].0 == item.gold && before[index].1 == item.gold;
            let now = after[index].0 == item.gold && after[index].1 == item.gold;
            if was && !now {
                broken += 1;
                rejected = true;
                println!("phase2 {seed} break `{}` mean {} -> {}. sum {} -> {}.", item.sentence, before[index].0, after[index].0, before[index].1, after[index].1);
            }
            if !members.contains(&item.sentence) && !was && now {
                fresh_hits.insert(item.sentence);
                println!("phase2 {seed} gained `{}` mean {} sum {}. lesson {}.", item.sentence, after[index].0, after[index].1, lesson_rows.contains(item.sentence));
            }
        }
        println!("phase2 {seed} broken {broken}. gained {}.", fresh_hits.len());
        gained = Some(match gained {
            None => fresh_hits,
            Some(shared) => shared.intersection(&fresh_hits).copied().collect(),
        });
    }
    let shared_gain = gained.unwrap_or_default();
    for sentence in &shared_gain {
        println!("phase2 shared gained `{sentence}`.");
    }
    if shared_gain.is_empty() { rejected = true; }
    for (seed, after) in SEEDS.iter().zip(&afters) {
        for sentence in members {
            let index = texts.iter().position(|text| text == sentence).unwrap();
            if after[index].0 != *tuple || after[index].1 != *tuple {
                println!("phase2 {seed} evidence `{sentence}` moved. stored `{tuple}`. got mean {} sum {}.", after[index].0, after[index].1);
                rejected = true;
            }
        }
    }
    let mut fresh = LocalModel::untrained_span_none(701)?;
    if fresh.parameters() != SPAN_NONE_PARAMETERS { bail!("the untrained copy is not the span reader") }
    let (_loss, fresh_views) = fresh.frozen_step(&rows, STEP, &texts, true)?;
    let mut untrained_match = false;
    for sentence in &shared_gain {
        let index = texts.iter().position(|text| text == sentence).unwrap();
        let now = fresh_views[index].1.mean_line == items[index].gold && fresh_views[index].1.sum_line == items[index].gold;
        println!("phase2 untrained `{sentence}` mean {} sum {}. matches {now}.", fresh_views[index].1.mean_line, fresh_views[index].1.sum_line);
        if now { untrained_match = true; }
    }
    if shared_gain.is_empty() {
        println!("phase2 untrained step taken true. there is no shared gain to compare.");
    }
    if untrained_match { rejected = true; }
    if rejected {
        println!("phase2 written false. phase 2 closed false.");
        finish(dir, &seated, &locked, &seated_before, &locked_before, false)?;
        return Ok(());
    }
    let folder = dir.join("maslow_v01239_unseated");
    if folder.exists() { bail!("the phase 2 folder is already on disk") }
    std::fs::create_dir_all(&folder)?;
    let mut wrote = false;
    let mut reload_failed = false;
    for ((seed, model), before) in SEEDS.iter().zip(models.iter_mut()).zip(&base) {
        let digest = model.parameter_digest()?;
        let (_loss, _) = model.frozen_step(&rows, STEP, &[], false)?;
        if model.parameter_digest()? == digest { bail!("seed {seed} did not keep the step") }
        let dest = folder.join(format!("watch-{seed}.safetensors"));
        model.write_weights(&dest)?;
        wrote = true;
        let loaded = LocalModel::open_none(&dest)?;
        if loaded.parameter_digest()? != model.parameter_digest()? {
            println!("phase2 {seed} reload digest mismatch.");
            reload_failed = true;
            break;
        }
        for (index, item) in items.iter().enumerate() {
            let (mean, sum) = loaded.read_tuple(item.sentence)?;
            let was = before[index].0 == item.gold && before[index].1 == item.gold;
            let now = mean == item.gold && sum == item.gold;
            let want = if shared_gain.contains(item.sentence) || was { true } else { continue; };
            if want && !now {
                println!("phase2 {seed} reload lost `{}` mean {mean} sum {sum}.", item.sentence);
                reload_failed = true;
            }
        }
        for sentence in members {
            let (mean, sum) = loaded.read_tuple(sentence)?;
            if mean != *tuple || sum != *tuple {
                println!("phase2 {seed} reload evidence `{sentence}` mean {mean} sum {sum}.");
                reload_failed = true;
            }
        }
        println!("phase2 {seed} reloaded digest {}.", loaded.parameter_digest()?);
    }
    if reload_failed {
        if wrote { let _ = std::fs::remove_dir_all(&folder); }
        println!("phase2 written false. phase 2 closed false.");
        finish(dir, &seated, &locked, &seated_before, &locked_before, false)?;
        return Ok(());
    }
    for (seed, bytes) in SEEDS.iter().zip(&prior_bytes) {
        let path = dir.join("maslow_v01227_unseated").join(format!("watch-{seed}.safetensors"));
        if std::fs::read(&path)? != *bytes { bail!("the phase 1 copy for seed {seed} was overwritten") }
    }
    println!("phase2 written true. phase 2 closed true. PEAK stays seated. the copy is not installed.");
    println!("phase2 losses {}.", losses.iter().map(|loss| format!("{loss:.6}")).collect::<Vec<_>>().join(" "));
    finish(dir, &seated, &locked, &seated_before, &locked_before, true)?;
    Ok(())
}

fn finish(dir: &Path, seated: &Path, locked: &Path, seated_before: &[u8], locked_before: &[u8], closed: bool) -> Result<()> {
    if std::fs::read(seated)? != seated_before || std::fs::read(locked)? != locked_before { bail!("a preserved file changed") }
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(seated)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(locked)?));
    if closed {
        println!("PASS: the phase 2 transaction held. The copy is not a seated reader.");
    } else {
        println!("PASS: the phase 2 read held. A failed check is not a seated reader.");
    }
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    let _ = dir;
    Ok(())
}

fn shared_groups<'a>(base: &[Vec<(String, String)>], items: &'a [Item]) -> BTreeMap<String, BTreeSet<&'a str>> {
    let one = groups(&base[0], items);
    let two = groups(&base[1], items);
    let mut shared = BTreeMap::new();
    for (tuple, members) in one {
        if two.get(&tuple) == Some(&members) { shared.insert(tuple, members); }
    }
    shared
}

fn groups<'a>(lines: &[(String, String)], items: &'a [Item]) -> BTreeMap<String, BTreeSet<&'a str>> {
    let mut grouped: BTreeMap<String, BTreeSet<&'a str>> = BTreeMap::new();
    for (index, item) in items.iter().enumerate() {
        if lines[index].0 != lines[index].1 || !grounded(item.sentence, &lines[index].0) { continue; }
        grouped.entry(lines[index].0.clone()).or_default().insert(item.sentence);
    }
    grouped.retain(|_, members| members.len() >= 2);
    grouped
}

fn conflicts(stored: &str, got: &str) -> bool {
    let left = fields(stored);
    let right = fields(got);
    right[0] == left[0] && right[1] == left[1] && (right[2] != left[2] || right[3] != left[3])
}

fn context_kind(tuple: &str) -> &'static str {
    if fields(tuple)[1].is_empty() { "absent" } else { "placed" }
}

fn load() -> Result<(Vec<Item>, BTreeSet<String>)> {
    let (diverse, anchors) = lesson(130)?;
    let mut lesson_rows = BTreeSet::new();
    for row in diverse.iter().chain(anchors.iter()) {
        lesson_rows.insert(row.sentence.clone());
    }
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
    let [entity, context, relation, outcome] = fields(tuple);
    if entity.is_empty() || outcome.is_empty() || !has_word(sentence, entity) || !has_word(sentence, outcome) { return false; }
    if !context.is_empty() && !has_word(sentence, context) { return false; }
    match relation {
        "is" => has_word(sentence, "is"),
        "is not" => has_word(sentence, "is") && has_word(sentence, "not"),
        _ => false,
    }
}

fn has_word(sentence: &str, word: &str) -> bool {
    sentence.split_whitespace().any(|token| token == word)
}

fn fields(line: &str) -> [&str; 4] {
    let mut parts = line.split('|');
    [parts.next().unwrap_or(""), parts.next().unwrap_or(""), parts.next().unwrap_or(""), parts.next().unwrap_or("")]
}
