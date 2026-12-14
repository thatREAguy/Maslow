//! v0.10.235. Why seed 211 gains no complete tuple.
//! The gradient is not applied as a search. The step is restored. Nothing is written.

use crate::clip::banks;
use crate::compiler::{LocalModel, SPAN_NONE_PARAMETERS};
use crate::foundation::{sha256_hex, LEADING_PARAMETERS, LEADING_READER};
use crate::quad::lesson;
use crate::route::OWN_FILE;
use anyhow::{bail, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const CHECKS: [(u64, u32); 2] = [(211, 2000), (223, 1600)];
const MAGNITUDES: [f64; 2] = [0.0025, 0.01];
const FIELDS: [&str; 4] = ["entity", "context", "relation", "outcome"];
const GRAD: [&str; 4] = ["entity", "copula", "context", "outcome"];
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
    println!("=== WHY v0.10.235 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("This command does not train. Each step is restored. Nothing is written.");
    println!("trained false. steps 0. file rewritten false. checkpoint frozen true.");
    println!("the loss is loss sign. the spans are the agreed read. gold is not an argument.");
    println!("magnitudes 0.0025 0.01. a larger magnitude is not tried.");
    println!("a shared gain is still required. a negative control is not a source.");
    println!("sha256 {}", sha256_hex(&seated_before));
    println!("locked sha256 {}", sha256_hex(&locked_before));
    let (items, lesson_rows) = load()?;
    let texts: Vec<&str> = items.iter().map(|item| item.sentence).collect();
    let known: BTreeSet<&str> = texts.iter().copied().collect();
    let mut models = Vec::new();
    let mut paths = Vec::new();
    let mut grouped: Vec<BTreeMap<String, Vec<usize>>> = Vec::new();
    for (seed, step) in CHECKS {
        let path = dir.join("maslow_v01202_pick").join(format!("watch-{seed}")).join(format!("watch-{seed}-{step}.safetensors"));
        if !path.is_file() { bail!("the pick file for seed {seed} is not on disk") }
        let model = LocalModel::open_none(&path)?;
        if model.parameters() != SPAN_NONE_PARAMETERS { bail!("seed {seed} is not the span reader") }
        println!("why {seed} pick digest {}.", model.parameter_digest()?);
        let mut groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (index, item) in items.iter().enumerate() {
            let (mean, sum) = model.read_tuple(item.sentence)?;
            if mean == sum && grounded(item.sentence, &mean) {
                groups.entry(mean).or_default().push(index);
            }
        }
        groups.retain(|_, members| members.len() >= 2);
        grouped.push(groups);
        paths.push(path);
        models.push(model);
    }
    let mut shared = Vec::new();
    for (tuple, members) in &grouped[0] {
        if grouped[1].get(tuple) == Some(members) {
            shared.push((tuple.clone(), members.clone()));
        }
    }
    if shared.len() != 1 { bail!("the shared group is not the one recorded") }
    let (tuple, members) = &shared[0];
    let evidence: Vec<&str> = members.iter().map(|index| items[*index].sentence).collect();
    println!("why shared `{tuple}`.");
    let mut grads = Vec::new();
    for (seed, model) in CHECKS.iter().map(|(seed, _)| *seed).zip(models.iter_mut()) {
        let digest = model.parameter_digest()?;
        let (loss, roles, pole) = model.evidence_grad(&evidence)?;
        if model.parameter_digest()? != digest { bail!("seed {seed} changed during the gradient") }
        if roles.len() < 5 { bail!("the role gradient is short") }
        for (index, name) in GRAD.iter().enumerate() {
            println!("why {seed} role {} {name} grad {:.6}.", index + 1, l2(&roles[index + 1]));
        }
        println!("why {seed} polarity grad {:.6}.", l2(&pole));
        println!("why {seed} loss {loss:.6}. step taken false.");
        grads.push((roles, pole));
    }
    for (index, name) in GRAD.iter().enumerate() {
        println!("why role {} {name} cosine {:.6}.", index + 1, cosine(&grads[0].0[index + 1], &grads[1].0[index + 1]));
    }
    println!("why polarity cosine {:.6}.", cosine(&grads[0].1, &grads[1].1));
    let mut watched = evidence.clone();
    for sentence in WATCH {
        if evidence.contains(&sentence) { continue; }
        if known.contains(sentence) {
            watched.push(sentence);
        } else {
            println!("why watch `{sentence}` not in the suite.");
        }
    }
    for (seed, model) in CHECKS.iter().map(|(seed, _)| *seed).zip(models.iter()) {
        for sentence in &watched {
            print_gap(seed, "before", sentence, &model.role_gap(sentence)?, lesson_rows.contains(*sentence));
        }
    }
    for (path, seed) in paths.iter().zip(CHECKS.iter().map(|(seed, _)| *seed)) {
        for magnitude in MAGNITUDES {
            let mut model = LocalModel::open_none(path)?;
            let (_loss, got, views) = model.keep_read(&evidence, magnitude, &texts)?;
            if got != *tuple { bail!("the step used a different read") }
            let mut counts = [0usize; 4];
            let mut both_gained = 0usize;
            for (item, (before, after)) in items.iter().zip(&views) {
                let was = before.mean_line == item.gold && before.sum_line == item.gold;
                let now = after.mean_line == item.gold && after.sum_line == item.gold;
                if !was && now && !evidence.contains(&item.sentence) { both_gained += 1; }
                let left = split(&before.mean_line);
                let right = split(&after.mean_line);
                for index in 0..4 {
                    if left[index] != right[index] { counts[index] += 1; }
                }
            }
            println!(
                "why {seed} {magnitude} mean entity changed {}. context changed {}. relation changed {}. outcome changed {}. both gained {both_gained}.",
                counts[0], counts[1], counts[2], counts[3]
            );
            for sentence in &watched {
                let Some((before, after)) = items.iter().zip(&views).find(|(item, _)| item.sentence == *sentence).map(|(_, pair)| pair) else { continue };
                let left = split(&before.mean_line);
                let right = split(&after.mean_line);
                let held: Vec<&str> = FIELDS.iter().enumerate().filter(|(index, _)| left[*index] == right[*index]).map(|(_, name)| *name).collect();
                let moved: Vec<&str> = FIELDS.iter().enumerate().filter(|(index, _)| left[*index] != right[*index]).map(|(_, name)| *name).collect();
                println!(
                    "why {seed} {magnitude} `{}` mean {} -> {}. held {}. moved {}.",
                    sentence, before.mean_line, after.mean_line, held.join(" "), moved.join(" ")
                );
                print_gap(seed, &format!("{magnitude} after"), sentence, &model.role_gap(sentence)?, lesson_rows.contains(*sentence));
            }
            drop(model);
        }
    }
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before { bail!("a preserved file changed") }
    println!("why written false. phase 2 closed false. PEAK stays seated.");
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked)?));
    println!("PASS: the why read held. A role gradient is not a seated reader.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

fn print_gap(seed: u64, when: &str, sentence: &str, gaps: &[(String, f32, String, f32)], lesson: bool) {
    for (index, (winner, winner_score, runner, runner_score)) in gaps.iter().enumerate() {
        let margin = winner_score - runner_score;
        println!(
            "why {seed} {when} `{sentence}` {role} winner {winner} {winner_score:.4}. runner {runner} {runner_score:.4}. margin {margin:.4}. lesson {lesson}.",
            role = GRAD[index]
        );
    }
}

fn split(line: &str) -> [&str; 4] {
    let mut parts = line.split('|');
    [parts.next().unwrap_or(""), parts.next().unwrap_or(""), parts.next().unwrap_or(""), parts.next().unwrap_or("")]
}

fn l2(values: &[f32]) -> f32 {
    values.iter().map(|value| value * value).sum::<f32>().sqrt()
}

fn cosine(left: &[f32], right: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    let mut left_norm = 0.0f32;
    let mut right_norm = 0.0f32;
    for (left, right) in left.iter().zip(right) {
        dot += left * right;
        left_norm += left * left;
        right_norm += right * right;
    }
    if left_norm == 0.0 || right_norm == 0.0 { return 0.0; }
    dot / left_norm.sqrt() / right_norm.sqrt()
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
    let [entity, context, relation, outcome] = split(tuple);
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
