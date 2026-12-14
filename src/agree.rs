//! v0.10.233. One restored loss_sign step from an agreed read.
//! The spans are that read. Gold is a score. Nothing is written.

use crate::clip::banks;
use crate::compiler::LocalModel;
use crate::foundation::{sha256_hex, LEADING_PARAMETERS, LEADING_READER};
use crate::quad::lesson;
use crate::route::OWN_FILE;
use anyhow::{bail, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const CHECKS: [(u64, u32); 2] = [(211, 2000), (223, 1600)];
const STEP: f64 = 0.0025;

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
    println!("=== AGREE v0.10.233 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("This command does not train. Each step is restored. Nothing is written.");
    println!("trained false. steps 0. file rewritten false. checkpoint frozen true.");
    println!("the loss is loss sign. the spans are the agreed read. gold is not an argument.");
    println!("step {STEP}. this is the recorded phase 1 magnitude. it is not a new search.");
    println!("a shared group is the candidate. a place drop is not shared, so it is not the step.");
    println!("phase 2 is not closed. phase 3 has not started.");
    println!("sha256 {}", sha256_hex(&seated_before));
    println!("locked sha256 {}", sha256_hex(&locked_before));
    let (items, lesson_rows) = load()?;
    let texts: Vec<&str> = items.iter().map(|item| item.sentence).collect();
    let mut models = Vec::new();
    let mut grouped: Vec<BTreeMap<String, Vec<usize>>> = Vec::new();
    for (seed, step) in CHECKS {
        let path = dir.join("maslow_v01202_pick").join(format!("watch-{seed}")).join(format!("watch-{seed}-{step}.safetensors"));
        if !path.is_file() { bail!("the pick file for seed {seed} is not on disk") }
        let model = LocalModel::open_none(&path)?;
        println!("agree {seed} pick digest {}.", model.parameter_digest()?);
        let mut groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (index, item) in items.iter().enumerate() {
            let (mean, sum) = model.read_tuple(item.sentence)?;
            if mean == sum && grounded(item.sentence, &mean) {
                groups.entry(mean).or_default().push(index);
            }
        }
        groups.retain(|_, members| members.len() >= 2);
        grouped.push(groups);
        models.push(model);
    }
    let mut shared = Vec::new();
    for (tuple, members) in &grouped[0] {
        let Some(other) = grouped[1].get(tuple) else { continue };
        if other == members {
            shared.push((tuple.clone(), members.clone()));
        }
    }
    println!("agree shared groups {}.", shared.len());
    if shared.is_empty() {
        println!("agree step taken false. gold supplied to the loss false.");
    }
    for (tuple, members) in &shared {
        let evidence: Vec<&str> = members.iter().map(|index| items[*index].sentence).collect();
        println!("agree shared `{tuple}`.");
        for index in members {
            println!("agree member `{}`. lesson {}.", items[*index].sentence, lesson_rows.contains(items[*index].sentence));
        }
        for (seed, model) in CHECKS.iter().map(|(seed, _)| seed).zip(models.iter_mut()) {
            let digest = model.parameter_digest()?;
            let (loss, got, views) = model.step_read(&evidence, STEP, &texts)?;
            if got != *tuple { bail!("the step used a different read") }
            if model.parameter_digest()? != digest { bail!("seed {seed} did not restore") }
            let evidence_set: BTreeSet<&str> = evidence.iter().copied().collect();
            let mut gained = 0usize;
            let mut broken = 0usize;
            let mut held = 0usize;
            for (item, (before, after)) in items.iter().zip(&views) {
                let was = before.mean_line == item.gold && before.sum_line == item.gold;
                let now = after.mean_line == item.gold && after.sum_line == item.gold;
                if evidence_set.contains(item.sentence) {
                    println!("agree {seed} source `{tuple}` mean {} -> {}. sum {} -> {}. not a transfer count.", before.mean_line, after.mean_line, before.sum_line, after.sum_line);
                    continue;
                }
                if was && now { held += 1; }
                if !was && now {
                    gained += 1;
                    println!("agree {seed} gained `{}`. lesson {}.", item.sentence, lesson_rows.contains(item.sentence));
                }
                if was && !now {
                    broken += 1;
                    println!("agree {seed} break `{}` mean {} -> {}. sum {} -> {}.", item.sentence, before.mean_line, after.mean_line, before.sum_line, after.sum_line);
                }
            }
            println!("agree {seed} loss {loss:.6}. gained {gained}. broken {broken}. held {held}. digest match true.");
        }
    }
    println!("agree written false. gold supplied to the loss false. phase 2 closed false.");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before { bail!("a preserved file changed") }
    println!("PEAK stays seated.");
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked)?));
    println!("PASS: the agree read held. A restored step is not a seated reader.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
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
