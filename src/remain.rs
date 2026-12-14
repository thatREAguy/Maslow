//! v0.10.234. The remaining phase 2 checks, on the agreed-read step.
//! A magnitude is written only if every check holds. Otherwise nothing is written.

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
const MAGNITUDES: [f64; 4] = [0.0025, 0.005, 0.01, 0.02];
const FOLDER: &str = "maslow_v01234_unseated";

struct Item {
    sentence: &'static str,
    gold: String,
}

struct Sweep {
    gained: BTreeSet<String>,
    broken: usize,
    evidence_held: bool,
}

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    if sha256_hex(&seated_before) != SEATED_HASH { bail!("the seated file is not the recorded reader") }
    if sha256_hex(&locked_before) != LOCKED_HASH { bail!("the locked checkpoint moved") }
    println!("=== REMAIN v0.10.234 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("The sweep is restored. A file is written only if the five checks hold.");
    println!("trained false. the seated file is not the target.");
    println!("the loss is loss sign. the spans are the agreed read. gold is not an argument.");
    println!("magnitudes 0.0025 0.005 0.01 0.02. these are not a training setting.");
    println!("the smallest clean shared magnitude is the only candidate.");
    println!("sha256 {}", sha256_hex(&seated_before));
    println!("locked sha256 {}", sha256_hex(&locked_before));
    let (items, lesson_rows) = load()?;
    let texts: Vec<&str> = items.iter().map(|item| item.sentence).collect();
    let mut paths = Vec::new();
    let mut models = Vec::new();
    let mut grouped: Vec<BTreeMap<String, Vec<usize>>> = Vec::new();
    for (seed, step) in CHECKS {
        let path = dir.join("maslow_v01202_pick").join(format!("watch-{seed}")).join(format!("watch-{seed}-{step}.safetensors"));
        if !path.is_file() { bail!("the pick file for seed {seed} is not on disk") }
        let model = LocalModel::open_none(&path)?;
        if model.parameters() != SPAN_NONE_PARAMETERS { bail!("seed {seed} is not the span reader") }
        println!("remain {seed} pick digest {}.", model.parameter_digest()?);
        let mut groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (index, item) in items.iter().enumerate() {
            let (mean, sum) = model.read_tuple(item.sentence)?;
            if mean == sum && grounded(item.sentence, &mean) {
                groups.entry(mean).or_default().push(index);
            }
        }
        groups.retain(|_, members| members.len() >= 2);
        grouped.push(groups);
        paths.push(path);
        models.push(model);
    }
    let mut shared = Vec::new();
    for (tuple, members) in &grouped[0] {
        if grouped[1].get(tuple) == Some(members) {
            shared.push((tuple.clone(), members.clone()));
        }
    }
    println!("remain shared groups {}.", shared.len());
    if shared.len() != 1 {
        println!("remain candidate false. written false. phase 2 closed false.");
        return finish(&seated, &locked, &seated_before, &locked_before);
    }
    let (tuple, members) = &shared[0];
    let evidence: Vec<&str> = members.iter().map(|index| items[*index].sentence).collect();
    let evidence_set: BTreeSet<&str> = evidence.iter().copied().collect();
    println!("remain shared `{tuple}`.");
    for sentence in &evidence {
        println!("remain member `{sentence}`. lesson {}.", lesson_rows.contains(*sentence));
    }
    let probes = probe_lines(tuple);
    for (seed, model) in CHECKS.iter().map(|(seed, _)| *seed).zip(models.iter()) {
        let (mean, sum) = model.read_tuple(&evidence[0])?;
        println!("remain {seed} before mean {mean}. sum {sum}.");
        for probe in &probes {
            let (mean, sum) = model.read_tuple(probe)?;
            println!("remain {seed} probe `{probe}` mean {mean}. sum {sum}. not trained.");
        }
    }
    let mut sweeps: Vec<Vec<Sweep>> = Vec::new();
    for (seed, model) in CHECKS.iter().map(|(seed, _)| *seed).zip(models.iter_mut()) {
        let mut rows = Vec::new();
        for magnitude in MAGNITUDES {
            let digest = model.parameter_digest()?;
            let (loss, got, views) = model.step_read(&evidence, magnitude, &texts)?;
            if got != *tuple { bail!("the step used a different read") }
            if model.parameter_digest()? != digest { bail!("seed {seed} did not restore") }
            let mut gained = BTreeSet::new();
            let mut broken = 0usize;
            let mut evidence_held = true;
            for (item, (before, after)) in items.iter().zip(&views) {
                if evidence_set.contains(item.sentence) {
                    if after.mean_line != *tuple || after.sum_line != *tuple {
                        evidence_held = false;
                    }
                    continue;
                }
                let was = before.mean_line == item.gold && before.sum_line == item.gold;
                let now = after.mean_line == item.gold && after.sum_line == item.gold;
                if !was && now {
                    gained.insert(item.sentence.to_string());
                    println!("remain {seed} {magnitude} gained `{}`. lesson {}.", item.sentence, lesson_rows.contains(item.sentence));
                }
                if was && !now {
                    broken += 1;
                    println!("remain {seed} {magnitude} break `{}` mean {} -> {}. sum {} -> {}.", item.sentence, before.mean_line, after.mean_line, before.sum_line, after.sum_line);
                }
            }
            println!("remain {seed} {magnitude} loss {loss:.6}. gained {}. broken {broken}. evidence held {evidence_held}.", gained.len());
            rows.push(Sweep { gained, broken, evidence_held });
        }
        sweeps.push(rows);
    }
    let mut candidate: Option<(f64, BTreeSet<String>)> = None;
    for (index, magnitude) in MAGNITUDES.iter().enumerate() {
        let left = &sweeps[0][index];
        let right = &sweeps[1][index];
        let both: BTreeSet<String> = left.gained.intersection(&right.gained).cloned().collect();
        let clean = !both.is_empty() && left.broken == 0 && right.broken == 0 && left.evidence_held && right.evidence_held;
        println!("remain {magnitude} shared gained {}. clean {clean}.", both.len());
        for sentence in &both {
            println!("remain {magnitude} shared `{sentence}`.");
        }
        if clean && candidate.is_none() {
            candidate = Some((*magnitude, both));
        }
    }
    let Some((magnitude, gained)) = candidate else {
        let mut fresh = LocalModel::untrained_span_none(701)?;
        if fresh.parameters() != SPAN_NONE_PARAMETERS { bail!("the untrained copy is not the span reader") }
        match fresh.step_read(&evidence, MAGNITUDES[0], &texts) {
            Ok(_) => println!("remain untrained step taken true. there is no trained gain to compare."),
            Err(error) => println!("remain untrained step taken false. {error}."),
        }
        println!("remain candidate false. written false. phase 2 closed false.");
        return finish(&seated, &locked, &seated_before, &locked_before);
    };
    let mut fresh = LocalModel::untrained_span_none(701)?;
    if fresh.parameters() != SPAN_NONE_PARAMETERS { bail!("the untrained copy is not the span reader") }
    let untrained_hit = match fresh.step_read(&evidence, magnitude, &texts) {
        Ok((_, _, views)) => {
            let mut hit = false;
            for (item, (_, after)) in items.iter().zip(&views) {
                if gained.contains(item.sentence) && after.mean_line == item.gold && after.sum_line == item.gold {
                    hit = true;
                    println!("remain untrained gained `{}`.", item.sentence);
                }
            }
            println!("remain untrained step taken true. matches trained gain {hit}.");
            hit
        }
        Err(error) => {
            println!("remain untrained step taken false. {error}. matches trained gain false.");
            false
        }
    };
    if untrained_hit {
        println!("remain candidate false. the untrained copy matched. written false. phase 2 closed false.");
        return finish(&seated, &locked, &seated_before, &locked_before);
    }
    let folder = dir.join(FOLDER);
    if folder.exists() { bail!("the remain folder is already on disk") }
    let mut kept = Vec::new();
    for (path, seed) in paths.iter().zip(CHECKS.iter().map(|(seed, _)| *seed)) {
        let mut model = LocalModel::open_none(path)?;
        let (loss, got, views) = model.keep_read(&evidence, magnitude, &texts)?;
        if got != *tuple { bail!("the kept step used a different read") }
        let mut evidence_held = true;
        let mut broken = 0usize;
        let mut still = 0usize;
        for (item, (before, after)) in items.iter().zip(&views) {
            if evidence_set.contains(item.sentence) {
                println!("remain {seed} kept `{}` mean {}. sum {}.", item.sentence, after.mean_line, after.sum_line);
                if after.mean_line != *tuple || after.sum_line != *tuple {
                    evidence_held = false;
                }
                continue;
            }
            let was = before.mean_line == item.gold && before.sum_line == item.gold;
            let now = after.mean_line == item.gold && after.sum_line == item.gold;
            if was && !now { broken += 1; }
            if gained.contains(item.sentence) && now { still += 1; }
        }
        for probe in &probes {
            let (mean, sum) = model.read_tuple(probe)?;
            println!("remain {seed} kept probe `{probe}` mean {mean}. sum {sum}. trained false.");
        }
        if !evidence_held || broken != 0 || still != gained.len() {
            println!("remain {seed} kept evidence held {evidence_held}. broken {broken}. gained {still} of {}. written false. phase 2 closed false.", gained.len());
            return finish(&seated, &locked, &seated_before, &locked_before);
        }
        println!("remain {seed} kept loss {loss:.6}. magnitude {magnitude}. broken 0. gained {still}.");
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
        for sentence in &evidence {
            let (mean, sum) = loaded.read_tuple(sentence)?;
            if mean != *tuple || sum != *tuple { bail!("seed {seed} did not reload the stored read") }
        }
        let mut still = 0usize;
        for item in &items {
            if !gained.contains(item.sentence) { continue; }
            let (mean, sum) = loaded.read_tuple(item.sentence)?;
            if mean == item.gold && sum == item.gold { still += 1; }
        }
        if still != gained.len() { bail!("seed {seed} did not reload the gained sentence") }
        println!("remain {seed} reloaded digest {digest}. gained {still} of {}.", gained.len());
    }
    println!("remain written true. gold supplied to the loss false. contradiction trained false. untrained matched false.");
    println!("phase 2 closed true. PEAK stays seated. the copy is not installed.");
    finish(&seated, &locked, &seated_before, &locked_before)
}

fn finish(seated: &Path, locked: &Path, seated_before: &[u8], locked_before: &[u8]) -> Result<()> {
    if std::fs::read(seated)? != seated_before || std::fs::read(locked)? != locked_before { bail!("a preserved file changed") }
    println!("PEAK stays seated.");
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(seated)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(locked)?));
    println!("PASS: the remain read held. A checked step is not a seated reader.");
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
