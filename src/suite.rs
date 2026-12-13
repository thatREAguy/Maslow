//! v0.10.216. The seventy sentences on seed 199 and seed 211. No step is taken.

use crate::align::{FRESH, PRIOR, RESERVED, Held};
use crate::bare::ROWS;
use crate::compiler::LocalModel;
use crate::forms::{FRONTED, TWENTY};
use crate::foundation::{sha256_hex, LEADING_PARAMETERS, LEADING_READER};
use crate::quad::UNTOUCHED;
use crate::route::OWN_FILE;
use anyhow::{bail, Result};
use std::path::Path;

const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    if sha256_hex(&seated_before) != SEATED_HASH { bail!("the seated file is not the recorded reader") }
    if sha256_hex(&locked_before) != LOCKED_HASH { bail!("the locked checkpoint moved") }
    println!("=== SUITE v0.10.216 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("This command does not train. No step is taken. No checkpoint is written.");
    println!("trained false. steps 0. file rewritten false. checkpoint frozen true.");
    println!("the read is point none. repair is not applied.");
    println!("placed neg on seed 211 is other 2 of 3. placed neg on seed 223 is other 1 of 3.");
    println!("sha256 {}", sha256_hex(&seated_before));
    println!("locked sha256 {}", sha256_hex(&locked_before));
    let early = weight(dir, 199, 3200);
    let known = weight(dir, 211, 2000);
    if !early.is_file() || !known.is_file() { bail!("a pick file is not on disk. this command does not train") }
    let model_199 = LocalModel::open_none(&early)?;
    let model_211 = LocalModel::open_none(&known)?;
    println!("suite seed 199 step 3200 parameters {}.", model_199.parameters());
    println!("suite seed 211 step 2000 parameters {}.", model_211.parameters());
    let mut mean_199 = 0usize;
    let mut sum_199 = 0usize;
    let mut mean_211 = 0usize;
    let mut sum_211 = 0usize;
    let mut only_199 = 0usize;
    let mut only_211 = 0usize;
    let mut both = 0usize;
    let mut neither = 0usize;
    let mut sentences = 0usize;
    for (label, rows) in banks() {
        let mut bank_mean_199 = 0usize;
        let mut bank_sum_199 = 0usize;
        let mut bank_mean_211 = 0usize;
        let mut bank_sum_211 = 0usize;
        for (sentence, gold) in &rows {
            sentences += 1;
            let (sum_a, mean_a) = model_199.point_none(sentence)?;
            let (sum_b, mean_b) = model_211.point_none(sentence)?;
            let mean_line_a = line(&mean_a);
            let sum_line_a = line(&sum_a);
            let mean_line_b = line(&mean_b);
            let sum_line_b = line(&sum_b);
            let hit_a = mean_line_a == *gold;
            let hit_b = mean_line_b == *gold;
            if hit_a { mean_199 += 1; bank_mean_199 += 1; }
            if sum_line_a == *gold { sum_199 += 1; bank_sum_199 += 1; }
            if hit_b { mean_211 += 1; bank_mean_211 += 1; }
            if sum_line_b == *gold { sum_211 += 1; bank_sum_211 += 1; }
            match (hit_a, hit_b) {
                (true, true) => both += 1,
                (true, false) => only_199 += 1,
                (false, true) => only_211 += 1,
                (false, false) => neither += 1,
            }
            if mean_line_a != mean_line_b || sum_line_a != sum_line_b {
                println!("suite {label} `{sentence}` 199 mean {mean_line_a} sum {sum_line_a}. 211 mean {mean_line_b} sum {sum_line_b}. gold {gold}.");
            }
        }
        println!("suite {label} 199 mean {bank_mean_199} of {}. sum {bank_sum_199} of {}.", rows.len(), rows.len());
        println!("suite {label} 211 mean {bank_mean_211} of {}. sum {bank_sum_211} of {}.", rows.len(), rows.len());
    }
    if sentences != 70 { bail!("the suite is not 70 sentences") }
    println!("suite 199 mean {mean_199} of 70. sum {sum_199} of 70.");
    println!("suite 211 mean {mean_211} of 70. sum {sum_211} of 70.");
    println!("suite mean only 199 {only_199}. only 211 {only_211}. both {both}. neither {neither}.");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked)?));
    println!("PASS: the suite read held. A higher slot is not a seated reader.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

fn line(point: &crate::compiler::FieldPoint) -> String {
    format!("{}|{}|{}|{}", point.entity, point.context, point.relation, point.outcome)
}

fn weight(dir: &Path, seed: u64, step: u32) -> std::path::PathBuf {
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
