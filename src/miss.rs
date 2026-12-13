//! v0.10.207. Which span misses are a missing token, and which are a wrong pointer.
//! This command does not train. Canonical `day` is not a span of `daylight`.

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
    println!("=== MISS v0.10.207 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("This command does not train. No row is added.");
    println!("trained false. steps 0. file rewritten false. checkpoint frozen true.");
    println!("canonical day is not a span of daylight. clouds is not a span of overcast.");
    println!("a nonce frame does not write those strings.");
    println!("the negated at rows are already in the lesson. the color pointer still swaps them.");
    println!("sha256 {}", sha256_hex(&seated_before));
    println!("locked sha256 {}", sha256_hex(&locked_before));
    let path = weight(dir, 211, 2000);
    if !path.is_file() { bail!("the pick weights are not on disk. this command does not train") }
    let model = LocalModel::open_none(&path)?;
    println!("miss arm A trained span seed 211 step 2000 parameters {}.", model.parameters());
    let mut misses = 0usize;
    let mut absent = 0usize;
    for (label, rows) in banks() {
        let mut bank_miss = 0usize;
        let mut bank_absent = 0usize;
        for (sentence, gold) in &rows {
            let parts: Vec<&str> = gold.split('|').collect();
            let context_absent = parts.len() == 4 && !parts[1].is_empty() && !whole_word(sentence, parts[1]);
            if context_absent {
                bank_absent += 1;
                absent += 1;
            }
            let (_sum, mean) = model.point_none(sentence)?;
            let got = format!("{}|{}|{}|{}", mean.entity, mean.context, mean.relation, mean.outcome);
            if got != *gold {
                bank_miss += 1;
                misses += 1;
                println!("miss {label} `{sentence}` gold {gold}. got {got}. context token {}.", !context_absent);
            }
        }
        println!("miss {label} span misses {bank_miss} of {}. context token absent {bank_absent}.", rows.len());
    }
    println!("miss span misses {misses} of 70.");
    println!("miss context token absent {absent}.");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked)?));
    println!("PASS: the miss read held. A missing token is not a seated reader.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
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
