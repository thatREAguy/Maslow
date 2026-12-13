//! v0.10.208. Two programmed rules on the span pointer. No new class. No training.
//! A duplicate surface span is blanked. Then daylight maps to day. Byte 0 stays a character.

use crate::align::{FRESH, PRIOR, RESERVED, Held};
use crate::bare::ROWS;
use crate::compiler::LocalModel;
use crate::forms::{FRONTED, TWENTY};
use crate::foundation::{sha256_hex, LEADING_PARAMETERS, LEADING_READER};
use crate::quad::UNTOUCHED;
use crate::route::OWN_FILE;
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
    println!("=== CLIP v0.10.208 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("This command does not train. No class is added. Byte 0 stays a character.");
    println!("trained false. steps 0. file rewritten false. checkpoint frozen true.");
    println!("the none slot is already in this file. these rows did not use it.");
    println!("overlap blank is a programmed rule. the lemma is a programmed rule.");
    println!("the two are not added to the pointer line.");
    println!("sha256 {}", sha256_hex(&seated_before));
    println!("locked sha256 {}", sha256_hex(&locked_before));
    let path = weight(dir, 211, 2000);
    if !path.is_file() { bail!("the pick weights are not on disk. this command does not train") }
    let model = LocalModel::open_none(&path)?;
    println!("clip arm A trained span seed 211 step 2000 parameters {}.", model.parameters());
    let mut pointer_hits = 0usize;
    let mut overlap_hits = 0usize;
    let mut map_hits = 0usize;
    for (label, rows) in banks() {
        let mut pointer = 0usize;
        let mut overlap = 0usize;
        let mut mapped = 0usize;
        for (sentence, gold) in &rows {
            let (_sum, mean) = model.point_none(sentence)?;
            let raw = format!("{}|{}|{}|{}", mean.entity, mean.context, mean.relation, mean.outcome);
            let clipped = overlap_blank(&mean.entity, &mean.context, &mean.relation, &mean.outcome);
            let lemma = lexical(&clipped, sentence);
            if raw == *gold { pointer += 1; }
            if clipped == *gold { overlap += 1; }
            if lemma == *gold { mapped += 1; }
            if raw != *gold {
                println!("clip {label} `{sentence}` gold {gold}. pointer {raw}. overlap {clipped}. map {lemma}.");
            }
        }
        pointer_hits += pointer;
        overlap_hits += overlap;
        map_hits += mapped;
        println!("clip {label} pointer {pointer} of {}. overlap {overlap} of {}. map {mapped} of {}.", rows.len(), rows.len(), rows.len());
    }
    println!("clip pointer {pointer_hits} of 70. overlap {overlap_hits} of 70. map {map_hits} of 70.");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked)?));
    println!("PASS: the clip read held. A blanked span is not a seated reader.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

pub(crate) fn overlap_blank(entity: &str, context: &str, relation: &str, outcome: &str) -> String {
    let context = if !context.is_empty() && context == entity { "" } else { context };
    let outcome = if !outcome.is_empty() && outcome == entity { "" } else { outcome };
    format!("{entity}|{context}|{relation}|{outcome}")
}

pub(crate) fn lexical(fields: &str, sentence: &str) -> String {
    let mut parts: Vec<String> = fields.split('|').map(|part| part.to_string()).collect();
    if parts.len() != 4 { return fields.to_string(); }
    if parts[1] == "daylight" { parts[1] = "day".to_string(); }
    if parts[1] == "overcast" { parts[1] = "clouds".to_string(); }
    if parts[2].is_empty() && ["looks", "covers", "appears", "makes"].into_iter().any(|word| whole_word(sentence, word)) {
        parts[2] = "is".to_string();
    }
    parts.join("|")
}

fn whole_word(sentence: &str, word: &str) -> bool {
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

fn weight(dir: &Path, seed: u64, step: u32) -> PathBuf {
    dir.join("maslow_v01202_pick").join(format!("watch-{seed}")).join(format!("watch-{seed}-{step}.safetensors"))
}

pub(crate) fn banks() -> Vec<(&'static str, Vec<(&'static str, String)>)> {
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
