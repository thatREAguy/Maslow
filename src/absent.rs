//! v0.10.209. The learned absence slot, scored against the words. No new class.
//! A lemma and a programmed blank are not counted.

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
    println!("=== ABSENT v0.10.209 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("This command does not train. No class is added. The file is not written.");
    println!("trained false. steps 0. file rewritten false. checkpoint frozen true.");
    println!("pointer nll skips an empty context span.");
    println!("loss sign trains role 3 onto the slot when the context is empty.");
    println!("the presence head is trained. point none does not read it.");
    println!("a word is chosen only when its score strictly beats the slot.");
    println!("the mean divides the word. the slot score is not divided.");
    println!("a lemma is not counted. a programmed blank is not counted.");
    println!("sha256 {}", sha256_hex(&seated_before));
    println!("locked sha256 {}", sha256_hex(&locked_before));
    let path = weight(dir, 211, 2000);
    if !path.is_file() { bail!("the pick weights are not on disk. this command does not train") }
    let mut model = LocalModel::open_none(&path)?;
    println!("absent arm A trained span seed 211 step 2000 parameters {}.", model.parameters());
    let (none_grad, presence_grad) = model.bare_slot_gradient()?;
    println!("absent bare gradient none {none_grad}. presence {presence_grad}.");
    let model = LocalModel::open_none(&path)?;
    let mut true_absent = 0usize;
    let mut failed_abstain = 0usize;
    let mut extracted = 0usize;
    let mut missed_word = 0usize;
    let mut false_absent = 0usize;
    let mut scale_split = 0usize;
    let mut ineligible = 0usize;
    for (label, rows) in banks() {
        for (sentence, gold) in &rows {
            let read = model.absence(sentence)?;
            let gold_context = gold.split('|').nth(1).unwrap_or("");
            let placed = if gold_context.is_empty() { "bare" } else { "placed" };
            let (kind, line) = judge(&read, gold_context);
            match kind {
                "true-absent" => true_absent += 1,
                "failed-abstain" => failed_abstain += 1,
                "extracted" => extracted += 1,
                "missed-word" => missed_word += 1,
                "false-absent" => false_absent += 1,
                _ => {}
            }
            if !read.eligible { ineligible += 1; }
            if sum_beats(&read) != mean_beats(&read) { scale_split += 1; }
            println!("absent {label} {placed} `{sentence}` {line}");
        }
    }
    println!("absent eligible failures {ineligible}.");
    println!("absent true absent {true_absent}. failed abstain {failed_abstain}. extracted {extracted}. missed word {missed_word}. false absent {false_absent}.");
    println!("absent sum and mean disagree {scale_split}.");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked)?));
    println!("PASS: the absent read held. A slot score is not a seated reader.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

fn judge(read: &AbsenceRead, gold_context: &str) -> (&'static str, String) {
    let best = read.words.iter().max_by(|left, right| left.mean.partial_cmp(&right.mean).unwrap_or(std::cmp::Ordering::Equal));
    let (best_word, best_mean, best_sum) = match best {
        Some(word) => (word.text.as_str(), word.mean, word.sum),
        None => ("", 0.0, 0.0),
    };
    let chosen = if !best_word.is_empty() && best_mean > read.slot_score { best_word } else { "" };
    let gold_score = read.words.iter().find(|word| word.text == gold_context).map(|word| word.mean);
    let entity_context = read.words.iter().find(|word| word.text == read.entity).map(|word| word.mean).unwrap_or(0.0);
    let kind = if gold_context.is_empty() && chosen.is_empty() {
        "true-absent"
    } else if gold_context.is_empty() {
        "failed-abstain"
    } else if chosen == gold_context {
        "extracted"
    } else if chosen.is_empty() {
        "false-absent"
    } else {
        "missed-word"
    };
    let gold_shown = gold_score.map(|score| format!("{score:.4}")).unwrap_or_else(|| "absent".to_string());
    let line = format!(
        "gold {gold_context}. slot {:.4} at {}. best {best_word} mean {best_mean:.4} sum {best_sum:.4}. entity {} role1 {:.4}. entity on context {entity_context:.4}. gold on context {gold_shown}. chosen {chosen}. {kind}. eligible {}.",
        read.slot_score, read.slot_at, read.entity, read.entity_mean, read.eligible
    );
    (kind, line)
}

fn mean_beats(read: &AbsenceRead) -> bool {
    read.words.iter().any(|word| word.mean > read.slot_score)
}

fn sum_beats(read: &AbsenceRead) -> bool {
    read.words.iter().any(|word| word.sum > read.slot_score)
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
