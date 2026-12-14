//! v0.10.236. Which existing loss piece moves which role.
//! No new term. No larger step. Nothing is written.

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
const STEP: f64 = 0.01;
const PIECES: [&str; 12] = ["full", "pole", "gate", "overlap", "verb", "subject", "place", "empty", "pair12", "pair13", "pair14", "margin"];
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

struct Edge {
    role: &'static str,
    side: &'static str,
    sentence: &'static str,
    margin: f32,
}

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    if sha256_hex(&seated_before) != SEATED_HASH { bail!("the seated file is not the recorded reader") }
    if sha256_hex(&locked_before) != LOCKED_HASH { bail!("the locked checkpoint moved") }
    println!("=== PIECES v0.10.236 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("This command does not train. Each step is restored. Nothing is written.");
    println!("trained false. steps 0. file rewritten false. checkpoint frozen true.");
    println!("the pieces are the existing loss. no piece is new. no piece is reweighted.");
    println!("magnitude {STEP}. a larger magnitude is not tried.");
    println!("a clean count is not a candidate. a negative control is not a source.");
    println!("sha256 {}", sha256_hex(&seated_before));
    println!("locked sha256 {}", sha256_hex(&locked_before));
    let (items, lesson_rows) = load()?;
    let texts: Vec<&str> = items.iter().map(|item| item.sentence).collect();
    let mut models = Vec::new();
    let mut evidence = Vec::new();
    let mut edges = Vec::new();
    for (seed, step) in CHECKS {
        let path = dir.join("maslow_v01202_pick").join(format!("watch-{seed}")).join(format!("watch-{seed}-{step}.safetensors"));
        if !path.is_file() { bail!("the pick file for seed {seed} is not on disk") }
        let model = LocalModel::open_none(&path)?;
        if model.parameters() != SPAN_NONE_PARAMETERS { bail!("seed {seed} is not the span reader") }
        println!("pieces {seed} pick digest {}.", model.parameter_digest()?);
        let mut groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (index, item) in items.iter().enumerate() {
            let (mean, sum) = model.read_tuple(item.sentence)?;
            if mean == sum && grounded(item.sentence, &mean) {
                groups.entry(mean).or_default().push(index);
            }
        }
        groups.retain(|_, members| members.len() >= 2);
        let mut shared = Vec::new();
        for (tuple, members) in &groups {
            shared.push((tuple.clone(), members.clone()));
        }
        models.push(model);
        edges.push(Vec::new());
        evidence.push(shared);
    }
    let left = &evidence[0];
    let right = &evidence[1];
    let mut agreed = Vec::new();
    for (tuple, members) in left {
        if right.iter().any(|(other, same)| other == tuple && same == members) {
            agreed.push((tuple.clone(), members.clone()));
        }
    }
    if agreed.len() != 1 { bail!("the shared group is not the one recorded") }
    let (tuple, members) = &agreed[0];
    if members.len() < 2 { bail!("the shared group is not an agreement") }
    let source: Vec<&str> = members.iter().map(|index| items[*index].sentence).collect();
    println!("pieces shared `{tuple}`.");
    for sentence in &source {
        println!("pieces member `{sentence}`. lesson {}.", lesson_rows.contains(*sentence));
    }
    for (seed, model) in CHECKS.iter().map(|(seed, _)| *seed).zip(models.iter()) {
        for sentence in source.iter().chain(WATCH.iter()) {
            print_slot(seed, sentence, model, lesson_rows.contains(*sentence))?;
        }
    }
    for ((seed, model), edge) in CHECKS.iter().map(|(seed, _)| *seed).zip(models.iter()).zip(edges.iter_mut()) {
        *edge = extremes(model, &items)?;
        for item in edge.iter() {
            println!("pieces {seed} edge {} {} `{}` margin {:.4}.", item.role, item.side, item.sentence, item.margin);
        }
    }
    for (seed, model) in CHECKS.iter().map(|(seed, _)| *seed).zip(models.iter_mut()) {
        let digest = model.parameter_digest()?;
        for piece in PIECES {
            let (loss, grad, pole, present) = model.piece_grad(&source, piece)?;
            let (_shift_loss, shift, pole_shift) = model.piece_shift(&source, piece, STEP)?;
            if model.parameter_digest()? != digest { bail!("seed {seed} did not restore") }
            println!(
                "pieces {seed} {piece} loss {loss:.6}. roles present {present}. entity grad {:.6} shift {:.6}. copula grad {:.6} shift {:.6}. context grad {:.6} shift {:.6}. outcome grad {:.6} shift {:.6}. polarity grad {pole:.6} shift {pole_shift:.6}.",
                grad[0], shift[0], grad[1], shift[1], grad[2], shift[2], grad[3], shift[3]
            );
        }
    }
    let mut seen = BTreeSet::new();
    let mut trials = Vec::new();
    for edge in &edges {
        for item in edge {
            if seen.insert(item.sentence) {
                trials.push(item.sentence);
            }
        }
    }
    let mut gained_by = BTreeMap::<&str, Vec<(u64, Vec<String>)>>::new();
    for sentence in trials {
        let mut reads = Vec::new();
        for model in &models {
            let (mean, sum) = model.read_tuple(sentence)?;
            reads.push(if mean == sum && grounded(sentence, &mean) { Some(mean) } else { None });
        }
        let shared_read = reads[0].is_some() && reads[0] == reads[1];
        println!("pieces source `{sentence}` shared read {shared_read}.");
        for ((seed, model), read) in CHECKS.iter().map(|(seed, _)| *seed).zip(models.iter_mut()).zip(reads.iter()) {
            if read.is_none() {
                println!("pieces {seed} source `{sentence}` not complete. step taken false.");
                continue;
            }
            let digest = model.parameter_digest()?;
            let (loss, got, views) = model.step_own(&[sentence], STEP, &texts)?;
            if model.parameter_digest()? != digest { bail!("seed {seed} did not restore") }
            let mut gained = Vec::new();
            let mut broken = 0usize;
            let mut control_moved = 0usize;
            for (item, (before, after)) in items.iter().zip(&views) {
                let was = before.mean_line == item.gold && before.sum_line == item.gold;
                let now = after.mean_line == item.gold && after.sum_line == item.gold;
                if was && !now { broken += 1; }
                if !was && now && item.sentence != sentence { gained.push(item.sentence.to_string()); }
                if WATCH.contains(&item.sentence) && before.mean_line != after.mean_line {
                    control_moved += 1;
                    println!("pieces {seed} source `{sentence}` control `{}` mean {} -> {}.", item.sentence, before.mean_line, after.mean_line);
                }
            }
            println!(
                "pieces {seed} source `{sentence}` loss {loss:.6}. read {got}. gained {}. broken {broken}. control moved {control_moved}.",
                gained.len()
            );
            for name in &gained {
                println!("pieces {seed} source `{sentence}` gained `{name}`. lesson {}.", lesson_rows.contains(name));
            }
            gained_by.entry(sentence).or_default().push((seed, gained));
        }
    }
    for (sentence, rows) in &gained_by {
        if rows.len() == 2 {
            let left: BTreeSet<&str> = rows[0].1.iter().map(String::as_str).collect();
            let right: BTreeSet<&str> = rows[1].1.iter().map(String::as_str).collect();
            let both: Vec<&&str> = left.intersection(&right).collect();
            println!("pieces `{sentence}` gained on two seeds {}.", both.len());
            for name in both {
                println!("pieces `{sentence}` gained on two seeds `{name}`.");
            }
        }
    }
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before { bail!("a preserved file changed") }
    println!("pieces candidate false. written false. phase 2 closed false. PEAK stays seated.");
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked)?));
    println!("PASS: the pieces read held. A piece is not a seated reader.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

fn print_slot(seed: u64, sentence: &str, model: &LocalModel, lesson: bool) -> Result<()> {
    let read = model.absence(sentence)?;
    let best_mean = read.words.iter().max_by(|left, right| left.mean.total_cmp(&right.mean));
    let best_sum = read.words.iter().max_by(|left, right| left.sum.total_cmp(&right.sum));
    let mean_word = best_mean.map(|word| word.text.as_str()).unwrap_or("");
    let mean_score = best_mean.map(|word| word.mean).unwrap_or(0.0);
    let sum_word = best_sum.map(|word| word.text.as_str()).unwrap_or("");
    let sum_score = best_sum.map(|word| word.sum).unwrap_or(0.0);
    println!(
        "pieces {seed} slot `{sentence}` mean {mean_word} {mean_score:.4} above {}. sum {sum_word} {sum_score:.4} above {}. slot {:.4}. lesson {lesson}.",
        mean_score > read.slot_score, sum_score > read.slot_score, read.slot_score
    );
    Ok(())
}

fn extremes(model: &LocalModel, items: &[Item]) -> Result<Vec<Edge>> {
    let mut entity = Vec::new();
    let mut context = Vec::new();
    for item in items {
        let (mean, sum) = model.read_tuple(item.sentence)?;
        if mean != sum || !grounded(item.sentence, &mean) { continue; }
        let gap = model.role_gap(item.sentence)?;
        if gap.len() < 4 { continue; }
        let entity_margin = gap[0].1 - gap[0].3;
        let read = model.absence(item.sentence)?;
        let best = read.words.iter().map(|word| word.mean).fold(0.0, f32::max);
        let context_margin = best - read.slot_score;
        entity.push(Edge { role: "entity", side: "", sentence: item.sentence, margin: entity_margin });
        context.push(Edge { role: "context", side: "", sentence: item.sentence, margin: context_margin });
    }
    Ok(vec![pick(&entity, false), pick(&entity, true), pick(&context, false), pick(&context, true)].into_iter().flatten().collect())
}

fn pick(edges: &[Edge], high: bool) -> Option<Edge> {
    let chosen = if high {
        edges.iter().max_by(|left, right| left.margin.total_cmp(&right.margin))
    } else {
        edges.iter().min_by(|left, right| left.margin.total_cmp(&right.margin))
    }?;
    Some(Edge { role: chosen.role, side: if high { "high" } else { "low" }, sentence: chosen.sentence, margin: chosen.margin })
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
    let mut parts = tuple.split('|');
    let entity = parts.next().unwrap_or("");
    let context = parts.next().unwrap_or("");
    let relation = parts.next().unwrap_or("");
    let outcome = parts.next().unwrap_or("");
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
