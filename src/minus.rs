//! v0.10.225. Full minus the existing gate piece. The loss is not changed.

use crate::clip::banks;
use crate::compiler::LocalModel;
use crate::foundation::{sha256_hex, LEADING_PARAMETERS, LEADING_READER};
use crate::quad::lesson;
use crate::route::OWN_FILE;
use anyhow::{bail, Result};
use std::collections::BTreeSet;
use std::path::Path;

const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const STEP: f64 = 0.002;
const ARMS: [&str; 5] = ["zero", "full", "gate", "rest", "pair14"];
const SOURCE: &str = "numbat is gray at rinn";
const SOURCE_GOLD: &str = "numbat|rinn|is|gray";

struct Row {
    sentence: &'static str,
    gold: String,
    lesson: bool,
}

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    if sha256_hex(&seated_before) != SEATED_HASH { bail!("the seated file is not the recorded reader") }
    if sha256_hex(&locked_before) != LOCKED_HASH { bail!("the locked checkpoint moved") }
    println!("=== MINUS v0.10.225 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("This command does not train. Each step is restored. Nothing is written.");
    println!("trained false. steps 0. file rewritten false. checkpoint frozen true.");
    println!("the loss is loss sign. rest is that sum minus the existing gate piece.");
    println!("the gate is not removed. no new loss term is added. the candidate gate is unchanged.");
    println!("seed 223 step 1600. source `{SOURCE}`. step {STEP}.");
    println!("a both-hit is the mean tuple and the sum tuple. a flip is not a candidate.");
    println!("PEAK stays seated.");
    println!("sha256 {}", sha256_hex(&seated_before));
    println!("locked sha256 {}", sha256_hex(&locked_before));
    let (rows, texts) = rows()?;
    let path = dir.join("maslow_v01202_pick").join("watch-223").join("watch-223-1600.safetensors");
    if !path.is_file() { bail!("the pick file for seed 223 step 1600 is not on disk. this command does not train") }
    let mut model = LocalModel::open_none(&path)?;
    let digest = model.parameter_digest()?;
    println!("minus 223 step 1600 parameters {}. digest {digest}.", model.parameters());
    for arm in ARMS {
        let (loss, views) = model.step_arm(SOURCE, "numbat", "rinn", "gray", STEP, &texts, arm)?;
        let again = model.parameter_digest()?;
        if again != digest { bail!("seed 223 was not restored on {arm}") }
        let mut both_before = 0usize;
        let mut both_after = 0usize;
        let mut both_gained = 0usize;
        let mut both_broken = 0usize;
        let mut lesson_broken = 0usize;
        let mut held_broken = 0usize;
        let mut lesson_rows = 0usize;
        let mut lesson_held = 0usize;
        let mut flips = 0usize;
        let mut lesson_flips = 0usize;
        let mut held_flips = 0usize;
        let mut contexts = 0usize;
        let mut negated = 0usize;
        let mut logit_up = 0usize;
        let mut logit_sum = 0.0f32;
        for (row, (before, after, pole_before, pole_after)) in rows.iter().zip(&views) {
            let was = before.mean_line == row.gold && before.sum_line == row.gold;
            let now = after.mean_line == row.gold && after.sum_line == row.gold;
            if was { both_before += 1; }
            if now { both_after += 1; }
            let before_relation = field(&before.mean_line, 2);
            let after_relation = field(&after.mean_line, 2);
            let before_context = field(&before.mean_line, 1);
            let after_context = field(&after.mean_line, 1);
            let lesson = if row.lesson { "true" } else { "false" };
            if row.sentence == SOURCE {
                println!(
                    "minus {arm} source mean {} -> {}. sum {} -> {}. logit {:.6} -> {:.6}. both {was} -> {now}. not a transfer count.",
                    before.mean_line, after.mean_line, before.sum_line, after.sum_line, pole_before, pole_after
                );
            }
            if row.lesson {
                lesson_rows += 1;
                if before.mean_line == after.mean_line && before.sum_line == after.sum_line {
                    lesson_held += 1;
                } else {
                    println!(
                        "minus {arm} lesson `{}` mean {} -> {}. sum {} -> {}. logit {:.6} -> {:.6}.",
                        row.sentence, before.mean_line, after.mean_line, before.sum_line, after.sum_line, pole_before, pole_after
                    );
                }
            }
            if before_relation == "is not" {
                negated += 1;
                let delta = pole_after - pole_before;
                logit_sum += delta;
                if delta > 0.0 { logit_up += 1; }
            }
            if row.sentence != SOURCE && !was && now {
                both_gained += 1;
                println!("minus {arm} both gained `{}`. lesson {lesson}.", row.sentence);
            }
            if row.sentence != SOURCE && was && !now {
                both_broken += 1;
                if row.lesson { lesson_broken += 1; } else { held_broken += 1; }
                println!(
                    "minus {arm} both broken `{}` mean {} -> {}. sum {} -> {}. lesson {lesson}.",
                    row.sentence, before.mean_line, after.mean_line, before.sum_line, after.sum_line
                );
            }
            if before_relation == "is not" && after_relation == "is" {
                flips += 1;
                if row.lesson { lesson_flips += 1; } else { held_flips += 1; }
                println!("minus {arm} flip `{}` is not -> is. lesson {lesson}. logit {:.6} -> {:.6}.", row.sentence, pole_before, pole_after);
            }
            if before_context != after_context && row.sentence != SOURCE {
                contexts += 1;
                println!("minus {arm} context `{}` {before_context} -> {after_context}. lesson {lesson}.", row.sentence);
            }
        }
        let mean_delta = if negated == 0 { 0.0 } else { logit_sum / negated as f32 };
        if arm == "zero" {
            println!("minus zero loss not taken. both {both_before} of {}. lesson held {lesson_held} of {lesson_rows}. is not rows {negated}. digest match true.", rows.len());
        } else {
            println!(
                "minus {arm} loss {loss:.6}. both {both_before} -> {both_after}. gained {both_gained}. broken {both_broken}. lesson broken {lesson_broken}. held broken {held_broken}. flips {flips}. lesson flips {lesson_flips}. held flips {held_flips}. context moves {contexts}. lesson held {lesson_held} of {lesson_rows}. is not logit up {logit_up} of {negated}. mean delta {mean_delta:.6}. digest match true.",
            );
        }
    }
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    println!("candidate gate unchanged. written false. the gate is not removed. PEAK stays seated.");
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked)?));
    println!("PASS: the minus read held. A subtracted piece is not a seated reader.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

fn field(line: &str, index: usize) -> &str {
    line.split('|').nth(index).unwrap_or("")
}

fn rows() -> Result<(Vec<Row>, Vec<&'static str>)> {
    let (diverse, anchors) = lesson(130)?;
    let mut known = BTreeSet::new();
    for row in diverse.iter().chain(anchors.iter()) {
        known.insert(row.sentence.clone());
    }
    let mut rows = Vec::new();
    let mut texts = Vec::new();
    let mut found = false;
    for (_, bank) in banks() {
        for (sentence, gold) in bank {
            if sentence == SOURCE {
                found = true;
                if gold != SOURCE_GOLD { bail!("the source gold does not match the suite: {gold}") }
            }
            let lesson = known.contains(sentence);
            if lesson { println!("minus scored in the lesson `{sentence}`."); }
            rows.push(Row { sentence, gold, lesson });
            texts.push(sentence);
        }
    }
    if texts.len() != 70 { bail!("the suite is not 70 sentences") }
    if !found { bail!("the source is not in the suite") }
    if known.contains(SOURCE) { bail!("the source is in the lesson") }
    println!("minus source in the lesson false. lesson rows {}. scored in the lesson {}.", known.len(), rows.iter().filter(|row| row.lesson).count());
    Ok((rows, texts))
}
