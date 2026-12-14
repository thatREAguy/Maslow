//! v0.10.232. Every group the unchanged admission rule forms.
//! Gold is a score. It is not the rule. Nothing is written.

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
const MISSED: &str = "bintur is not dark at fjeld";

struct Item {
    suite: &'static str,
    sentence: &'static str,
    gold: String,
}

struct Read {
    mean: String,
    sum: String,
}

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    if sha256_hex(&seated_before) != SEATED_HASH { bail!("the seated file is not the recorded reader") }
    if sha256_hex(&locked_before) != LOCKED_HASH { bail!("the locked checkpoint moved") }
    println!("=== CENSUS v0.10.232 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("This command does not train. Nothing is written. No loss is taken.");
    println!("trained false. steps 0. file rewritten false. checkpoint frozen true.");
    println!("the admission rule is unchanged. a group is every sentence with the same complete grounded read.");
    println!("gold is a score. gold is not the group. a lesson sentence is marked. the mark is not the rule.");
    println!("context is not substituted. the missed contradiction is not repaired.");
    println!("phase 2 is not closed. phase 3 has not started.");
    println!("sha256 {}", sha256_hex(&seated_before));
    println!("locked sha256 {}", sha256_hex(&locked_before));
    let (items, lesson_rows) = load()?;
    let mut shared: BTreeMap<String, usize> = BTreeMap::new();
    for (seed, step) in CHECKS {
        let pick_path = dir.join("maslow_v01202_pick").join(format!("watch-{seed}")).join(format!("watch-{seed}-{step}.safetensors"));
        let unseated_path = dir.join("maslow_v01227_unseated").join(format!("watch-{seed}.safetensors"));
        if !pick_path.is_file() { bail!("the pick file for seed {seed} is not on disk") }
        if !unseated_path.is_file() { bail!("the unseated file for seed {seed} is not on disk. this command does not train") }
        let before = std::fs::read(&unseated_path)?;
        let pick = LocalModel::open_none(&pick_path)?;
        let unseated = LocalModel::open_none(&unseated_path)?;
        println!("census {seed} pick digest {}. file sha256 {}.", pick.parameter_digest()?, sha256_hex(&before));
        let mut reads = Vec::new();
        for item in &items {
            reads.push(read_of(&pick, item.sentence)?);
        }
        let mut both = 0usize;
        let mut complete = 0usize;
        let mut groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (index, read) in reads.iter().enumerate() {
            if read.mean == read.sum && read.mean == items[index].gold { both += 1; }
            if read.mean == read.sum && grounded(items[index].sentence, &read.mean) {
                complete += 1;
                groups.entry(read.mean.clone()).or_default().push(index);
            }
        }
        let mut admitted = 0usize;
        let mut false_groups = 0usize;
        let mut true_groups = 0usize;
        for (tuple, members) in &groups {
            if members.len() < 2 { continue; }
            admitted += 1;
            let mut golds = BTreeSet::new();
            let mut in_lesson = false;
            for index in members {
                golds.insert(items[*index].gold.as_str());
                if lesson_rows.contains(items[*index].sentence) { in_lesson = true; }
            }
            let bank_same = golds.len() == 1;
            let read_bank = bank_same && golds.contains(tuple.as_str());
            if read_bank { true_groups += 1; } else { false_groups += 1; }
            let key = format!("{tuple}|{}", members.iter().map(|index| items[*index].sentence).collect::<Vec<_>>().join("|"));
            *shared.entry(key).or_insert(0) += 1;
            println!(
                "census {seed} group `{tuple}` members {}. bank same {bank_same}. read bank {read_bank}. lesson {in_lesson}.",
                members.len()
            );
            for index in members {
                println!("census {seed} member `{}`. suite {}. bank `{}`. lesson {}.", items[*index].sentence, items[*index].suite, items[*index].gold, lesson_rows.contains(items[*index].sentence));
            }
        }
        let mut bank_pairs = 0usize;
        let mut grouped_pairs = 0usize;
        let mut equal_ungrounded = 0usize;
        let mut differ = 0usize;
        for left in 0..items.len() {
            for right in (left + 1)..items.len() {
                if items[left].gold != items[right].gold { continue; }
                bank_pairs += 1;
                let a = &reads[left];
                let b = &reads[right];
                let equal = a.mean == a.sum && b.mean == b.sum && a.mean == b.mean;
                let grouped = equal && grounded(items[left].sentence, &a.mean) && grounded(items[right].sentence, &b.mean);
                if grouped {
                    grouped_pairs += 1;
                } else if equal {
                    equal_ungrounded += 1;
                    println!("census {seed} bank pair not grouped `{}` `{}` equal true. grounded false. bank `{}`.", items[left].sentence, items[right].sentence, items[left].gold);
                } else {
                    differ += 1;
                    println!("census {seed} bank pair not grouped `{}` `{}` equal false. left {} | {}. right {} | {}. bank `{}`.", items[left].sentence, items[right].sentence, a.mean, a.sum, b.mean, b.sum, items[left].gold);
                }
            }
        }
        let missed = unseated.read_tuple(MISSED)?;
        let stored = unseated.read_tuple("bintur is dark at fjeld")?;
        let detected = is_conflict(&stored.0, &missed.0, &missed.1);
        println!("census {seed} missed `{MISSED}` mean {}. sum {}. conflict {detected}. not repaired. written false.", missed.0, missed.1);
        let after = std::fs::read(&unseated_path)?;
        if after != before { bail!("the unseated file for seed {seed} changed") }
        println!("census {seed} sentences {}. both-hit {both} of {}. complete {complete} of {}.", items.len(), items.len(), items.len());
        println!("census {seed} groups {admitted}. bank match {true_groups}. bank differ {false_groups}.");
        println!("census {seed} bank pairs {bank_pairs}. grouped {grouped_pairs}. equal not grounded {equal_ungrounded}. reads differ {differ}.");
        println!("census {seed} file sha256 after {}.", sha256_hex(&after));
    }
    println!("census shared groups {}.", shared.values().filter(|count| **count == 2).count());
    for (name, count) in &shared {
        if *count == 2 { println!("census shared `{name}`."); }
    }
    println!("census update taken false. gold supplied to a loss false.");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before { bail!("a preserved file changed") }
    println!("phase 2 closed false. written false. PEAK stays seated.");
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked)?));
    println!("PASS: the census read held. A full count is not a seated reader.");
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
    for (suite, bank) in banks() {
        for (sentence, gold) in bank {
            if !seen.insert(sentence) { bail!("`{sentence}` is in two suites") }
            items.push(Item { suite, sentence, gold });
        }
    }
    if items.len() != 70 { bail!("the suite is not 70 sentences") }
    let mut marks = 0usize;
    for item in &items {
        if lesson_rows.contains(item.sentence) {
            marks += 1;
            println!("census lesson `{}`.", item.sentence);
        }
    }
    println!("census sentences {}. lesson marks {marks}. the mark is not the group.", items.len());
    Ok((items, lesson_rows))
}

fn read_of(model: &LocalModel, sentence: &str) -> Result<Read> {
    let (mean, sum) = model.read_tuple(sentence)?;
    Ok(Read { mean, sum })
}

fn is_conflict(stored: &str, mean: &str, sum: &str) -> bool {
    let left = fields(stored);
    let mean = fields(mean);
    let sum = fields(sum);
    mean[0] == left[0] && mean[1] == left[1] && sum[0] == left[0] && sum[1] == left[1] && (mean[2] != left[2] || mean[3] != left[3])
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
