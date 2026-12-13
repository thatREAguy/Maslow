//! v0.10.206. The repaired sentences, and the span pointer with no repair.
//! This command does not train. The seventy suites are one clause each.

use crate::align::{FRESH, PRIOR, RESERVED, Held};
use crate::bare::ROWS;
use crate::compiler::{LocalModel, SPAN_NONE_PARAMETERS};
use crate::forms::{FRONTED, TWENTY};
use crate::foundation::{sha256_hex, LEADING_PARAMETERS, LEADING_READER};
use crate::quad::UNTOUCHED;
use crate::route::OWN_FILE;
use crate::stem::{guard_clauses, stem_trace};
use anyhow::{bail, Result};
use std::path::{Path, PathBuf};

const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    if sha256_hex(&seated_before) != SEATED_HASH { bail!("the seated file is not the recorded reader") }
    if sha256_hex(&locked_before) != LOCKED_HASH { bail!("the locked checkpoint moved") }
    println!("=== RAW v0.10.206 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("This command does not train. No checkpoint is written.");
    println!("trained false. steps 0. file rewritten false. checkpoint frozen true.");
    println!("a neural field is a gold slot the color pointer already had.");
    println!("an empty gold slot that is already empty counts.");
    println!("these suites are not split. the raw column is already the full sentence.");
    println!("the span line is point none. repair is not applied.");
    println!("sha256 {}", sha256_hex(&seated_before));
    println!("locked sha256 {}", sha256_hex(&locked_before));
    let banks = banks();
    let mut sentences = 0usize;
    let mut split = 0usize;
    for (_, rows) in &banks {
        for (sentence, _) in rows {
            sentences += 1;
            if guard_clauses(sentence).len() != 1 { split += 1; }
        }
    }
    println!("raw suite sentences {sentences}. split {split}.");
    let arm_a = weight(dir, 211, 2000);
    if !arm_a.is_file() { bail!("the pick weights are not on disk. this command does not train") }
    let trained = LocalModel::open_none(&arm_a)?;
    let untrained = LocalModel::untrained_span_none(701)?;
    if trained.parameters() != SPAN_NONE_PARAMETERS || untrained.parameters() != SPAN_NONE_PARAMETERS {
        bail!("a file is not the span-none layout")
    }
    println!("raw arm A trained span seed 211 step 2000 parameters {}.", trained.parameters());
    list_repairs("A", &trained, &banks)?;
    score_span("A", &trained, &banks)?;
    println!("raw arm B untrained span seed 701 steps 0 parameters {}.", untrained.parameters());
    list_repairs("B", &untrained, &banks)?;
    score_span("B", &untrained, &banks)?;
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked)?));
    println!("PASS: the raw read held. A printed repair is not a seated reader.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

fn list_repairs(arm: &str, model: &LocalModel, banks: &[(&str, Vec<(&str, String)>)]) -> Result<()> {
    for (label, rows) in banks {
        let mut changed = 0usize;
        for (sentence, gold) in rows {
            let trace = stem_trace(model, sentence)?;
            if trace.repaired != trace.raw {
                changed += 1;
                println!("raw arm {arm} {label} repair `{sentence}` raw {} repaired {} gold {gold}.", trace.raw, trace.repaired);
            }
        }
        println!("raw arm {arm} {label} repair rows {changed}.");
    }
    Ok(())
}

fn score_span(arm: &str, model: &LocalModel, banks: &[(&str, Vec<(&str, String)>)]) -> Result<()> {
    for (label, rows) in banks {
        let mut hits = 0usize;
        for (sentence, gold) in rows {
            let (_sum, mean) = model.point_none(sentence)?;
            if format!("{}|{}|{}|{}", mean.entity, mean.context, mean.relation, mean.outcome) == *gold {
                hits += 1;
            }
        }
        println!("raw arm {arm} {label} span mean {hits} of {}. repair not applied.", rows.len());
    }
    Ok(())
}

fn weight(dir: &Path, seed: u64, step: u32) -> PathBuf {
    dir.join("maslow_v01202_pick").join(format!("watch-{seed}")).join(format!("watch-{seed}-{step}.safetensors"))
}

fn banks() -> Vec<(&'static str, Vec<(&'static str, String)>)> {
    vec![
        ("eight", ROWS.iter().map(|row| (row.sentence, format!("{}|{}|{}|{}", row.entity, row.context, row.relation, row.outcome))).collect()),
        ("fresh", FRESH.iter().map(|row| (row.sentence, gold_held(row))).collect()),
        ("prior", PRIOR.iter().map(|row| (row.sentence, gold_held(row))).collect()),
        ("reserved", RESERVED.iter().map(|row| (row.sentence, gold_held(row))).collect()),
        ("fronted", FRONTED.iter().map(|(sentence, gold)| (*sentence, (*gold).to_string())).collect()),
        ("twenty", TWENTY.iter().map(|(sentence, gold)| (*sentence, (*gold).to_string())).collect()),
        ("untouched", UNTOUCHED.iter().map(|(sentence, gold)| (*sentence, (*gold).to_string())).collect()),
    ]
}

fn gold_held(row: &Held) -> String {
    format!("{}|{}|{}|{}", row.entity, row.context, row.relation, row.outcome)
}
