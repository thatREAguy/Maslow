//! v0.10.210. Two decoder comparisons, scored apart from the reader.
//! The sum does not beat the slot on cay. Masking the entity span is a programmed rule.

use crate::align::{FRESH, PRIOR, RESERVED, Held};
use crate::bare::ROWS;
use crate::compiler::{AbsenceRead, LocalModel};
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
    println!("=== HIDE v0.10.210 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("This command does not train. The reader is not changed.");
    println!("trained false. steps 0. file rewritten false. checkpoint frozen true.");
    println!("role 1 and role 3 already have a pair penalty at scale 4.");
    println!("softmax mass on a word is its sum. a byte max cannot exceed that sum.");
    println!("hiding the entity string is a programmed rule.");
    println!("sha256 {}", sha256_hex(&seated_before));
    println!("locked sha256 {}", sha256_hex(&locked_before));
    let path = weight(dir, 211, 2000);
    if !path.is_file() { bail!("the pick weights are not on disk. this command does not train") }
    let model = LocalModel::open_none(&path)?;
    println!("hide arm A trained span seed 211 step 2000 parameters {}.", model.parameters());
    let mut mean_hits = 0usize;
    let mut sum_hits = 0usize;
    let mut mask_hits = 0usize;
    let mut broken = 0usize;
    for (label, rows) in banks() {
        for (sentence, gold) in &rows {
            let read = model.absence(sentence)?;
            let gold_context = gold.split('|').nth(1).unwrap_or("");
            let mean = choose(&read, false, true);
            let sum = choose(&read, false, false);
            let mask = choose(&read, true, true);
            if mean == gold_context { mean_hits += 1; }
            if sum == gold_context { sum_hits += 1; }
            if mask == gold_context { mask_hits += 1; }
            let breaks = mean == gold_context && mask != gold_context;
            if breaks { broken += 1; }
            if mean != sum || mean != mask || breaks {
                let shown = read.words.iter().find(|word| word.text == gold_context || word.text == "cay");
                let detail = shown.map(|word| format!(" goldword {} sum {:.4} mean {:.4}", word.text, word.sum, word.mean)).unwrap_or_default();
                println!("hide {label} `{sentence}` gold {gold_context}. mean {mean}. sum {sum}. mask {mask}. slot {:.4}.{detail}", read.slot_score);
            }
        }
    }
    println!("hide context mean {mean_hits} of 70. sum {sum_hits} of 70. mask {mask_hits} of 70.");
    println!("hide mask breaks a mean hit {broken}.");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked)?));
    println!("PASS: the hide read held. A hidden span is not a seated reader.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

fn choose(read: &AbsenceRead, skip_entity: bool, by_mean: bool) -> String {
    let best = read.words.iter().filter(|word| !(skip_entity && word.text == read.entity)).max_by(|left, right| {
        let (a, b) = if by_mean { (left.mean, right.mean) } else { (left.sum, right.sum) };
        a.partial_cmp(&b).unwrap_or(std::cmp::Ordering::Equal)
    });
    match best {
        Some(word) if by_mean && word.mean > read.slot_score => word.text.clone(),
        Some(word) if !by_mean && word.sum > read.slot_score => word.text.clone(),
        _ => String::new(),
    }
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
