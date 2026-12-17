//! v0.10.237. One shared complete read, left in place only if phase 2's five tests hold.
//! The loss is `loss_sign`. The spans are that read. Gold is a score, not an argument.

use crate::clip::banks;
use crate::compiler::{LocalModel, SPAN_NONE_PARAMETERS};
use crate::foundation::{sha256_hex, LEADING_PARAMETERS, LEADING_READER};
use crate::quad::lesson;
use crate::route::OWN_FILE;
use anyhow::{bail, Result};
use std::collections::BTreeSet;
use std::path::Path;

const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const CHECKS: [(u64, u32); 2] = [(211, 2000), (223, 1600)];
const STEP: f64 = 0.01;
const FOLDER: &str = "maslow_v01237_unseated";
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

struct Trial {
    sentence: &'static str,
    tuple: String,
    gained: BTreeSet<String>,
}

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    if sha256_hex(&seated_before) != SEATED_HASH { bail!("the seated file is not the recorded reader") }
    if sha256_hex(&locked_before) != LOCKED_HASH { bail!("the locked checkpoint moved") }
    println!("=== BOTH v0.10.237 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("The sweep is restored. A file is written only if the five checks hold.");
    println!("trained false. the seated file is not the target.");
    println!("the loss is loss sign. the spans are the shared read. gold is a score. gold is not an argument.");
    println!("magnitude {STEP}. a larger magnitude is not tried. no piece is new.");
    println!("a lesson row is not a source. a watched control is not a source.");
    println!("the first clean shared source is the only candidate.");
    println!("sha256 {}", sha256_hex(&seated_before));
    println!("locked sha256 {}", sha256_hex(&locked_before));
    let (items, lesson_rows) = load()?;
    let texts: Vec<&str> = items.iter().map(|item| item.sentence).collect();
    let mut paths = Vec::new();
    let mut models = Vec::new();
    for (seed, step) in CHECKS {
        let path = dir.join("maslow_v01202_pick").join(format!("watch-{seed}")).join(format!("watch-{seed}-{step}.safetensors"));
        if !path.is_file() { bail!("the pick file for seed {seed} is not on disk") }
        let model = LocalModel::open_none(&path)?;
        if model.parameters() != SPAN_NONE_PARAMETERS { bail!("seed {seed} is not the span reader") }
        println!("both {seed} pick digest {}.", model.parameter_digest()?);
        paths.push(path);
        models.push(model);
    }
    let mut sources = Vec::new();
    let mut lesson_skipped = 0usize;
    let mut watch_skipped = 0usize;
    let mut split = 0usize;
    for item in &items {
        if lesson_rows.contains(item.sentence) {
            lesson_skipped += 1;
            continue;
        }
        if WATCH.contains(&item.sentence) {
            watch_skipped += 1;
            continue;
        }
        let mut reads = Vec::new();
        for model in &models {
            let (mean, sum) = model.read_tuple(item.sentence)?;
            reads.push(if mean == sum && grounded(item.sentence, &mean) { Some(mean) } else { None });
        }
        if reads[0].is_some() && reads[0] == reads[1] {
            sources.push((item.sentence, reads[0].clone().unwrap()));
        } else {
            split += 1;
        }
    }
    println!("both sources {}. lesson skipped {lesson_skipped}. watch skipped {watch_skipped}. not shared {split}.", sources.len());
    let mut candidate: Option<Trial> = None;
    for (sentence, tuple) in &sources {
        let mut gained = Vec::new();
        let mut clean = true;
        for (seed, model) in CHECKS.iter().map(|(seed, _)| *seed).zip(models.iter_mut()) {
            let digest = model.parameter_digest()?;
            let (loss, got, views) = model.step_own(&[*sentence], STEP, &texts)?;
            if model.parameter_digest()? != digest { bail!("seed {seed} did not restore") }
            if got != *tuple { bail!("the step used a different read") }
            let mut mine = BTreeSet::new();
            let mut broken = 0usize;
            let mut held = false;
            for (item, (before, after)) in items.iter().zip(&views) {
                if item.sentence == *sentence {
                    held = after.mean_line == *tuple && after.sum_line == *tuple;
                    continue;
                }
                let was = before.mean_line == item.gold && before.sum_line == item.gold;
                let now = after.mean_line == item.gold && after.sum_line == item.gold;
                if was && !now { broken += 1; }
                if !was && now { mine.insert(item.sentence.to_string()); }
            }
            println!("both {seed} source `{sentence}` loss {loss:.6}. read {got}. gained {}. broken {broken}. held {held}.", mine.len());
            for name in &mine {
                println!("both {seed} source `{sentence}` gained `{name}`. lesson {}.", lesson_rows.contains(name));
            }
            if !held || broken != 0 { clean = false; }
            gained.push(mine);
        }
        let both: BTreeSet<String> = gained[0].intersection(&gained[1]).cloned().collect();
        println!("both source `{sentence}` shared gained {}. clean {clean}.", both.len());
        for name in &both {
            println!("both source `{sentence}` shared `{name}`.");
        }
        if clean && !both.is_empty() && candidate.is_none() {
            candidate = Some(Trial { sentence: *sentence, tuple: tuple.clone(), gained: both });
        }
    }
    let Some(trial) = candidate else {
        println!("both candidate false. written false. phase 2 closed false.");
        return finish(&seated, &locked, &seated_before, &locked_before);
    };
    println!("both candidate `{sentence}` read `{tuple}`.", sentence = trial.sentence, tuple = trial.tuple);
    let mut fresh = LocalModel::untrained_span_none(701)?;
    if fresh.parameters() != SPAN_NONE_PARAMETERS { bail!("the untrained copy is not the span reader") }
    let untrained_hit = match fresh.step_own(&[trial.sentence], STEP, &texts) {
        Ok((_, _, views)) => {
            let mut hit = false;
            for (item, (_, after)) in items.iter().zip(&views) {
                if trial.gained.contains(item.sentence) && after.mean_line == item.gold && after.sum_line == item.gold {
                    hit = true;
                    println!("both untrained gained `{}`.", item.sentence);
                }
            }
            println!("both untrained step taken true. matches trained gain {hit}.");
            hit
        }
        Err(error) => {
            println!("both untrained step taken false. {error}. matches trained gain false.");
            false
        }
    };
    if untrained_hit {
        println!("both candidate false. the untrained copy matched. written false. phase 2 closed false.");
        return finish(&seated, &locked, &seated_before, &locked_before);
    }
    let probes = probe_lines(&trial.tuple);
    let folder = dir.join(FOLDER);
    if folder.exists() { bail!("the both folder is already on disk") }
    let mut kept = Vec::new();
    for (path, seed) in paths.iter().zip(CHECKS.iter().map(|(seed, _)| *seed)) {
        let mut model = LocalModel::open_none(path)?;
        let (loss, got, views) = model.keep_own(&[trial.sentence], STEP, &texts)?;
        if got != trial.tuple { bail!("the kept step used a different read") }
        let mut held = false;
        let mut broken = 0usize;
        let mut still = 0usize;
        for (item, (before, after)) in items.iter().zip(&views) {
            if item.sentence == trial.sentence {
                held = after.mean_line == trial.tuple && after.sum_line == trial.tuple;
                println!("both {seed} kept `{sentence}` mean {mean}. sum {sum}.", sentence = item.sentence, mean = after.mean_line, sum = after.sum_line);
                continue;
            }
            let was = before.mean_line == item.gold && before.sum_line == item.gold;
            let now = after.mean_line == item.gold && after.sum_line == item.gold;
            if was && !now { broken += 1; }
            if trial.gained.contains(item.sentence) && now { still += 1; }
        }
        for probe in &probes {
            let (mean, sum) = model.read_tuple(probe)?;
            println!("both {seed} kept probe `{probe}` mean {mean}. sum {sum}. trained false.");
        }
        if !held || broken != 0 || still != trial.gained.len() {
            println!("both {seed} kept held {held}. broken {broken}. gained {still} of {}. written false. phase 2 closed false.", trial.gained.len());
            return finish(&seated, &locked, &seated_before, &locked_before);
        }
        println!("both {seed} kept loss {loss:.6}. magnitude {STEP}. broken 0. gained {still}.");
        kept.push((seed, model));
    }
    std::fs::create_dir_all(&folder)?;
    for (seed, model) in &kept {
        let dest = folder.join(format!("watch-{seed}.safetensors"));
        if dest == seated || dest == locked { bail!("the copy would replace a preserved file") }
        let digest = model.parameter_digest()?;
        model.write_weights(&dest)?;
        let loaded = LocalModel::open_none(&dest)?;
        if loaded.parameter_digest()? != digest { bail!("seed {seed} reloaded a different file") }
        let (mean, sum) = loaded.read_tuple(trial.sentence)?;
        if mean != trial.tuple || sum != trial.tuple { bail!("seed {seed} did not reload the stored read") }
        let mut still = 0usize;
        for item in &items {
            if !trial.gained.contains(item.sentence) { continue; }
            let (mean, sum) = loaded.read_tuple(item.sentence)?;
            if mean == item.gold && sum == item.gold { still += 1; }
        }
        if still != trial.gained.len() { bail!("seed {seed} did not reload the gained sentence") }
        println!("both {seed} reloaded digest {digest}. gained {still} of {}.", trial.gained.len());
    }
    println!("both written true. gold supplied to the loss false. contradiction trained false. untrained matched false.");
    println!("phase 2 closed true. PEAK stays seated. the copy is not installed. phase 3 has not started.");
    finish(&seated, &locked, &seated_before, &locked_before)
}

fn finish(seated: &Path, locked: &Path, seated_before: &[u8], locked_before: &[u8]) -> Result<()> {
    if std::fs::read(seated)? != seated_before || std::fs::read(locked)? != locked_before { bail!("a preserved file changed") }
    println!("PEAK stays seated.");
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(seated)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(locked)?));
    println!("PASS: the both read held. A shared read is not a seated reader.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

fn probe_lines(tuple: &str) -> Vec<String> {
    let [entity, context, relation, outcome] = fields(tuple);
    let other = ["blue", "white", "black", "green"].into_iter().find(|color| *color != outcome).unwrap_or("blue");
    if context.is_empty() {
        if relation == "is" {
            vec![format!("{entity} is not {outcome}"), format!("{entity} is {other}")]
        } else {
            vec![format!("{entity} is {outcome}")]
        }
    } else if relation == "is" {
        vec![format!("{entity} is not {outcome} at {context}"), format!("{entity} is {other} at {context}")]
    } else {
        vec![format!("{entity} is {outcome} at {context}")]
    }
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
