//! v0.10.238. The three clean sources, side by side.
//! Gold scores a line. Gold does not select an update. Nothing is written.

use crate::clip::banks;
use crate::compiler::{LocalModel, MoveView, SPAN_NONE_PARAMETERS};
use crate::foundation::{sha256_hex, LEADING_PARAMETERS, LEADING_READER};
use crate::quad::lesson;
use crate::route::OWN_FILE;
use anyhow::{bail, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const CHECKS: [(u64, u32); 2] = [(211, 2000), (223, 1600)];
const STEP: f64 = 0.01;
const SOURCES: [&str; 3] = ["mink is pale at auk", "okapi is gray", "okapi is gray at puna"];
const SEALED: [(&str, &str); 4] = [
    ("nave is pale", "nave||is|pale"),
    ("pith is not white", "pith||is not|white"),
    ("nave is gray at unst", "nave|unst|is|gray"),
    ("pith is not blue at cloy", "pith|cloy|is not|blue"),
];
const WATCH: [&str; 11] = [
    "quokka is not white",
    "quokka is not white at carr",
    "silt is not white",
    "tapir is not white",
    "zebu is not white",
    "numbat is gray",
    "numbat is gray at rinn",
    "tahr is gray",
    "tahr is gray at cay",
    "tenrec is pale",
    "tenrec is pale at sike",
];
const FIELDS: [&str; 4] = ["entity", "context", "relation", "outcome"];

struct Item {
    kind: &'static str,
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
    println!("=== BESIDE v0.10.238 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("This command does not train. Each step is restored. Nothing is written.");
    println!("trained false. steps 0. file rewritten false. checkpoint frozen true.");
    println!("the loss is loss sign. the spans are each source's own read. gold is not an argument.");
    println!("a scored gain is not a selection. a joint step is not assumed to hold.");
    println!("magnitude {STEP}. a larger magnitude is not tried. no piece is new.");
    println!("sha256 {}", sha256_hex(&seated_before));
    println!("locked sha256 {}", sha256_hex(&locked_before));
    let (items, lesson_rows) = load()?;
    let texts: Vec<&str> = items.iter().map(|item| item.sentence).collect();
    let mut models = Vec::new();
    let mut grads: BTreeMap<(u64, &str), Vec<f32>> = BTreeMap::new();
    for (seed, step) in CHECKS {
        let path = dir.join("maslow_v01202_pick").join(format!("watch-{seed}")).join(format!("watch-{seed}-{step}.safetensors"));
        if !path.is_file() { bail!("the pick file for seed {seed} is not on disk") }
        let mut model = LocalModel::open_none(&path)?;
        if model.parameters() != SPAN_NONE_PARAMETERS { bail!("seed {seed} is not the span reader") }
        println!("beside {seed} pick digest {}.", model.parameter_digest()?);
        for sentence in SOURCES {
            let (mean, sum) = model.read_tuple(sentence)?;
            if mean != sum || !grounded(sentence, &mean) { bail!("`{sentence}` is not a complete read on seed {seed}") }
            println!("beside {seed} source `{sentence}` read {mean}. lesson {}.", lesson_rows.contains(sentence));
            let digest = model.parameter_digest()?;
            let (loss, role, pole, flat) = model.each_grad(&[sentence])?;
            if model.parameter_digest()? != digest { bail!("seed {seed} moved during a gradient") }
            println!(
                "beside {seed} source `{sentence}` loss {loss:.6}. entity grad {:.6}. copula grad {:.6}. context grad {:.6}. outcome grad {:.6}. polarity grad {pole:.6}.",
                role[0], role[1], role[2], role[3]
            );
            grads.insert((seed, sentence), flat);
        }
        let (loss, role, pole, _) = model.each_grad(&SOURCES)?;
        println!(
            "beside {seed} joint grad loss {loss:.6}. entity grad {:.6}. copula grad {:.6}. context grad {:.6}. outcome grad {:.6}. polarity grad {pole:.6}. not a step.",
            role[0], role[1], role[2], role[3]
        );
        models.push(model);
    }
    for seed in CHECKS.iter().map(|(seed, _)| *seed) {
        for index in 0..SOURCES.len() {
            for other in index + 1..SOURCES.len() {
                let left = &grads[&(seed, SOURCES[index])];
                let right = &grads[&(seed, SOURCES[other])];
                println!("beside {seed} cosine `{}` `{}` {:.6}.", SOURCES[index], SOURCES[other], cosine(left, right));
            }
        }
    }
    let mut baseline: BTreeMap<u64, Vec<(String, String)>> = BTreeMap::new();
    let mut arms: BTreeMap<(u64, String), Vec<(String, String)>> = BTreeMap::new();
    let orders: [(&str, [&str; 3]); 2] = [
        ("seq mink first", SOURCES),
        ("seq puna first", ["okapi is gray at puna", "okapi is gray", "mink is pale at auk"]),
    ];
    for (seed, model) in CHECKS.iter().map(|(seed, _)| *seed).zip(models.iter_mut()) {
        let digest = model.parameter_digest()?;
        let base = lines(model, &items)?;
        baseline.insert(seed, base.clone());
        for sentence in SOURCES {
            let (loss, got, views) = model.step_own(&[sentence], STEP, &texts)?;
            if model.parameter_digest()? != digest { bail!("seed {seed} did not restore") }
            let after = pair_lines(&views);
            report(seed, &format!("single `{sentence}`"), loss, &items, &base, &after, &lesson_rows);
            println!("beside {seed} single `{sentence}` span read {got}.");
            arms.insert((seed, format!("single {sentence}")), after);
        }
        let (loss, tuples, views) = model.batch_own(&SOURCES, STEP, &texts)?;
        if model.parameter_digest()? != digest { bail!("seed {seed} did not restore") }
        let after = pair_lines(&views);
        report(seed, "joint", loss, &items, &base, &after, &lesson_rows);
        println!("beside {seed} joint reads {}.", tuples.join(" | "));
        arms.insert((seed, "joint".to_string()), after);
        for (name, order) in orders {
            let (losses, views) = model.seq_own(&order, STEP, &texts)?;
            if model.parameter_digest()? != digest { bail!("seed {seed} did not restore") }
            let after = pair_lines(&views);
            report(seed, name, losses.iter().sum(), &items, &base, &after, &lesson_rows);
            println!("beside {seed} {name} losses {:.6} {:.6} {:.6}.", losses[0], losses[1], losses[2]);
            arms.insert((seed, name.to_string()), after);
        }
    }
    let before_groups = shared_groups(baseline.get(&211).unwrap(), baseline.get(&223).unwrap(), &items);
    println!("beside before shared groups {}.", before_groups.len());
    for (tuple, members) in &before_groups {
        println!("beside before shared `{tuple}` members {}.", members.len());
    }
    for name in ["joint", "seq mink first", "seq puna first"] {
        let left = arms.get(&(211, name.to_string())).unwrap();
        let right = arms.get(&(223, name.to_string())).unwrap();
        let groups = shared_groups(left, right, &items);
        let mut kept = 0usize;
        for (tuple, members) in &before_groups {
            if groups.get(tuple) == Some(members) { kept += 1; }
        }
        println!("beside {name} shared groups {}. before groups still shared {kept} of {}.", groups.len(), before_groups.len());
        let mut conflicts = 0usize;
        for (tuple, _) in &before_groups {
            conflicts += conflict_count(tuple, left, &items) + conflict_count(tuple, right, &items);
        }
        println!("beside {name} conflict reads {conflicts}. not repaired. written false.");
    }
    for sentence in SOURCES {
        let single_name = format!("single {sentence}");
        for seed in [211u64, 223] {
            let single = &arms[&(seed, single_name.clone())];
            let base = baseline.get(&seed).unwrap();
            let mut changed = Vec::new();
            for (index, item) in items.iter().enumerate() {
                if item.kind == "suite" && single[index] != base[index] { changed.push(index); }
            }
            for name in ["joint", "seq mink first", "seq puna first"] {
                let after = &arms[&(seed, name.to_string())];
                let held = changed.iter().filter(|index| after[**index] == single[**index]).count();
                println!("beside {seed} {name} kept single `{sentence}` {held} of {}.", changed.len());
            }
        }
    }
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before { bail!("a preserved file changed") }
    println!("beside written false. a scored gain is not a selection. phase 2 closed false. phase 3 has not started.");
    println!("PEAK stays seated.");
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked)?));
    println!("PASS: the beside read held. A side-by-side step is not a seated reader.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

fn report(seed: u64, arm: &str, loss: f32, items: &[Item], before: &[(String, String)], after: &[(String, String)], lesson_rows: &BTreeSet<String>) {
    let mut moved = 0usize;
    let mut gold_before = 0usize;
    let mut gold_after = 0usize;
    for (index, item) in items.iter().enumerate() {
        if item.kind != "suite" { continue; }
        let was = before[index].0 == item.gold && before[index].1 == item.gold;
        let now = after[index].0 == item.gold && after[index].1 == item.gold;
        if was { gold_before += 1; }
        if now { gold_after += 1; }
        if before[index] == after[index] { continue; }
        moved += 1;
        if WATCH.contains(&item.sentence) || SOURCES.contains(&item.sentence) {
            println!(
                "beside {seed} {arm} `{sentence}` mean {before_mean} -> {after_mean}. {change}. lesson {lesson}. gold score {was} -> {now}.",
                sentence = item.sentence,
                before_mean = before[index].0,
                after_mean = after[index].0,
                change = field_change(&before[index].0, &after[index].0),
                lesson = lesson_rows.contains(item.sentence)
            );
        }
    }
    for (index, item) in items.iter().enumerate() {
        if item.kind != "sealed" { continue; }
        let was = before[index].0 == item.gold && before[index].1 == item.gold;
        let now = after[index].0 == item.gold && after[index].1 == item.gold;
        println!(
            "beside {seed} {arm} sealed `{sentence}` mean {before_mean} -> {after_mean}. sum {before_sum} -> {after_sum}. gold score {was} -> {now}.",
            sentence = item.sentence,
            before_mean = before[index].0,
            after_mean = after[index].0,
            before_sum = before[index].1,
            after_sum = after[index].1
        );
    }
    println!("beside {seed} {arm} loss {loss:.6}. suite moved {moved}. gold both-hit {gold_before} -> {gold_after}. that count is a score. it is not a selection.");
}

fn lines(model: &LocalModel, items: &[Item]) -> Result<Vec<(String, String)>> {
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        out.push(model.read_tuple(item.sentence)?);
    }
    Ok(out)
}

fn pair_lines(views: &[(MoveView, MoveView)]) -> Vec<(String, String)> {
    views.iter().map(|(_, after)| (after.mean_line.clone(), after.sum_line.clone())).collect()
}

fn shared_groups(left: &[(String, String)], right: &[(String, String)], items: &[Item]) -> BTreeMap<String, BTreeSet<&'static str>> {
    let one = groups(left, items);
    let two = groups(right, items);
    let mut shared = BTreeMap::new();
    for (tuple, members) in one {
        if two.get(&tuple) == Some(&members) { shared.insert(tuple, members); }
    }
    shared
}

fn groups(lines: &[(String, String)], items: &[Item]) -> BTreeMap<String, BTreeSet<&'static str>> {
    let mut grouped: BTreeMap<String, BTreeSet<&'static str>> = BTreeMap::new();
    for (index, item) in items.iter().enumerate() {
        if item.kind != "suite" { continue; }
        if lines[index].0 != lines[index].1 || !grounded(item.sentence, &lines[index].0) { continue; }
        grouped.entry(lines[index].0.clone()).or_default().insert(item.sentence);
    }
    grouped.retain(|_, members| members.len() >= 2);
    grouped
}

fn conflict_count(stored: &str, lines: &[(String, String)], items: &[Item]) -> usize {
    let left = fields(stored);
    let mut count = 0usize;
    for (index, item) in items.iter().enumerate() {
        if item.kind != "suite" || lines[index].0 != lines[index].1 { continue; }
        let got = fields(&lines[index].0);
        if got[0] == left[0] && got[1] == left[1] && (got[2] != left[2] || got[3] != left[3]) { count += 1; }
    }
    count
}

fn field_change(before: &str, after: &str) -> String {
    let left = fields(before);
    let right = fields(after);
    let mut parts = Vec::new();
    for index in 0..4 {
        if left[index] != right[index] {
            parts.push(format!("{} {} -> {}", FIELDS[index], left[index], right[index]));
        }
    }
    if parts.is_empty() { "fields held".to_string() } else { parts.join(". ") }
}

fn cosine(left: &[f32], right: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    let mut left_norm = 0.0f32;
    let mut right_norm = 0.0f32;
    for (one, other) in left.iter().zip(right) {
        dot += one * other;
        left_norm += one * one;
        right_norm += other * other;
    }
    let denom = left_norm.sqrt() * right_norm.sqrt();
    if denom == 0.0 { 0.0 } else { dot / denom }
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
            items.push(Item { kind: "suite", sentence, gold });
        }
    }
    if items.len() != 70 { bail!("the suite is not 70 sentences") }
    for (sentence, gold) in SEALED {
        if lesson_rows.contains(sentence) { bail!("`{sentence}` is in the lesson") }
        if seen.contains(sentence) { bail!("`{sentence}` is already an eval row") }
        items.push(Item { kind: "sealed", sentence, gold: gold.to_string() });
    }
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
