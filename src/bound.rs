//! v0.10.75. Function-word mask, role exclusivity, and relocated roles.
//! Each change is trained alone before they are combined.
//! The 48-step pool is the control. No parameter is added.

use crate::acquire::find_checkpoint;
use crate::compiler::{train_anchored, train_constrained, trained_sentences, BoundRead, LocalModel, SpanRow};
use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use std::collections::BTreeSet;
use std::path::Path;
use std::time::Instant;

const STEPS: u32 = 48;
const SEEDS: [u64; 3] = [7, 11, 13];
const MEMORY: &str = "maslow_v0175.json";

struct Gold {
    sentence: String,
    entity: String,
    context: String,
    relation: String,
    outcome: String,
    kind: String,
}

struct Bag {
    entity: usize,
    context: usize,
    relation: usize,
    outcome: usize,
    full: usize,
}

struct Arm {
    name: &'static str,
    mask: bool,
    exclusive: bool,
    relocated: bool,
}

const ARMS: [Arm; 5] = [
    Arm { name: "control", mask: false, exclusive: false, relocated: false },
    Arm { name: "mask", mask: true, exclusive: false, relocated: false },
    Arm { name: "exclusive", mask: false, exclusive: true, relocated: false },
    Arm { name: "relocated", mask: false, exclusive: false, relocated: true },
    Arm { name: "combined", mask: true, exclusive: true, relocated: true },
];

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v0175_bound");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&dir.join("examples").join("bound"), &root.join("bound"))?;
    let stored = root.join(checkpoint.file_name().unwrap());
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let exe = std::env::current_exe()?;
    println!("=== BOUND v0.10.75 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    let read = spawn(&exe, &root, "bound-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before { bail!("the reader checkpoint changed") }
    if !read.contains("PASS: the bound read held.") { bail!("bound read did not hold") }
    let reload = spawn(&exe, &root, "bound-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the bound reload held.") { bail!("bound reload did not hold") }
    println!("PASS: the bound protocol held. A constraint is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    let varied = load_lesson(&dir.join("bound").join("varied.tsv"))?;
    let relocated = load_lesson(&dir.join("bound").join("relocated.tsv"))?;
    let gold = load_gold(&dir.join("bound").join("score.txt"))?;
    let clear: Vec<&Gold> = gold.iter().filter(|row| row.kind == "clear").collect();
    let apart: Vec<&Gold> = gold.iter().filter(|row| row.kind == "apart").collect();
    if clear.len() != 12 || apart.len() != 6 { bail!("the bound split moved") }
    let trained: BTreeSet<&str> = trained_sentences().into_iter().collect();
    let lesson_words: BTreeSet<&str> = varied.iter().chain(relocated.iter()).flat_map(|row| row.sentence.split_whitespace()).collect();
    for row in varied.iter().chain(relocated.iter()) {
        if row.sentence.len() > 32 || trained.contains(row.sentence.as_str()) { bail!("a lesson sentence did not fit") }
    }
    for row in clear.iter().chain(apart.iter()) {
        for word in [&row.entity, &row.context, &row.outcome] {
            if lesson_words.contains(word.as_str()) { bail!("a held-out word was in the lesson") }
        }
    }
    let anchor = anchor_bag(&clear);
    if anchor.full != clear.len() { bail!("the anchor rule missed a clear sentence") }
    let mut control_full = [0usize; 3];
    let mut beats = [0usize; 5];
    let mut best_full = 0usize;
    println!("sentences 12. seeds are shuffles, not 36 sentences. updates {STEPS}. parameters added 0.");
    println!("anchor clear {}", show(&anchor, clear.len()));
    for (seed_index, seed) in SEEDS.iter().copied().enumerate() {
        for (arm_index, arm) in ARMS.iter().enumerate() {
            let rows = if arm.relocated { &relocated } else { &varied };
            let file = dir.join(format!("maslow_v0175_{}_{seed}.safetensors", arm.name));
            let started = Instant::now();
            let note = if arm.mask || arm.exclusive {
                train_constrained(&path, &file, &shuffled(rows, seed), STEPS, arm.mask, arm.exclusive)?
            } else {
                train_anchored(&path, &file, &shuffled(rows, seed), STEPS)?
            };
            let wall = started.elapsed().as_millis();
            if !note.source_unchanged || note.parameters != LEADING_PARAMETERS || note.steps != STEPS { bail!("a side file wrote the leading checkpoint or changed the size") }
            let model = LocalModel::open(&file)?;
            let (bag, reads) = score_model(&model, &clear, arm.mask, arm.exclusive)?;
            check_constraint(arm, &reads)?;
            if arm.name == "control" { control_full[seed_index] = bag.full; }
            if bag.full > control_full[seed_index] { beats[arm_index] += 1; }
            best_full = best_full.max(bag.full);
            println!("seed {seed} {} updates {STEPS} wall {wall} ms {}", arm.name, show(&bag, clear.len()));
            if seed == SEEDS[0] {
                for (row, read) in clear.iter().zip(reads.iter()) {
                    if read.entity == row.entity && read.context == row.context && read.outcome == row.outcome { continue; }
                    println!("seed {seed} {} miss `{}` chose {}/{}/{} mass {:.2}/{:.2}/{:.2}", arm.name, row.sentence, read.entity, read.context, read.outcome, read.entity_mass, read.context_mass, read.outcome_mass);
                }
            }
            let apart_bag = score_model(&model, &apart, arm.mask, arm.exclusive)?.0;
            println!("seed {seed} {} apart {}", arm.name, show(&apart_bag, apart.len()));
            std::fs::remove_file(&file)?;
        }
    }
    if std::fs::read(&path)? != before { bail!("the reader checkpoint changed") }
    let mut evidence = Session::blank();
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir.join("bound").join("ledger"))? {
        let found = entry?.path();
        if found.extension().and_then(|ext| ext.to_str()) == Some("txt") { files.push(found); }
    }
    files.sort();
    if files.len() != 2 { bail!("the external evidence was not two documents") }
    for file in &files {
        if evidence.note_observation(&std::fs::read(file)?).is_none() { bail!("an evidence document was not new") }
    }
    if evidence.standing("n9001", "dawn", "is", "hot") != Some("consistent") { bail!("the external evidence did not stand on its own") }
    evidence.save(&dir.join(MEMORY))?;
    let stored = std::fs::read_to_string(dir.join(MEMORY))?;
    if stored.contains("\"neural\"") || stored.contains("cobble") { bail!("a neural proposal entered the ledger") }
    println!("mask beats control on {} of 3 seeds. exclusive beats control on {} of 3 seeds. relocated beats control on {} of 3 seeds. combined beats control on {} of 3 seeds.", beats[1], beats[2], beats[3], beats[4]);
    println!("above anchor {}. best full {best_full}/12. neural admitted 0. leading bytes unchanged true. parameters {LEADING_PARAMETERS}.", best_full > anchor.full);
    println!("PASS: the bound read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let session = Session::load(&dir.join(MEMORY))?;
    let stored = std::fs::read_to_string(dir.join(MEMORY))?;
    if session.standing("n9001", "dawn", "is", "hot") != Some("consistent") || stored.contains("\"neural\"") || stored.contains("cobble") {
        bail!("the reloaded ledger did not keep the separation")
    }
    println!("evidence retained true. neural facts stored false. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the bound reload held.");
    Ok(())
}

fn check_constraint(arm: &Arm, reads: &[BoundRead]) -> Result<()> {
    for read in reads {
        if arm.mask {
            for word in [&read.entity, &read.context, &read.outcome] {
                if word == "at" || word == "is" || word == "not" { bail!("a masked pointer landed on a function word") }
            }
        }
        if arm.exclusive {
            let words = [&read.entity, &read.context, &read.outcome];
            if words[0] == words[1] || words[0] == words[2] || words[1] == words[2] { bail!("an exclusive pointer repeated a word") }
        }
    }
    Ok(())
}

fn score_model(model: &LocalModel, rows: &[&Gold], mask: bool, exclusive: bool) -> Result<(Bag, Vec<BoundRead>)> {
    let mut bag = Bag { entity: 0, context: 0, relation: 0, outcome: 0, full: 0 };
    let mut reads = Vec::new();
    for row in rows {
        let read = model.point_bound(&row.sentence, mask, exclusive)?;
        if read.entity == row.entity { bag.entity += 1; }
        if read.context == row.context { bag.context += 1; }
        let relation_ok = read.relation == row.relation || (row.relation == "absent" && read.relation.is_empty());
        if relation_ok { bag.relation += 1; }
        if read.outcome == row.outcome { bag.outcome += 1; }
        if read.entity == row.entity && read.context == row.context && read.outcome == row.outcome && relation_ok { bag.full += 1; }
        reads.push(read);
    }
    Ok((bag, reads))
}

fn anchor_bag(rows: &[&Gold]) -> Bag {
    let mut bag = Bag { entity: 0, context: 0, relation: 0, outcome: 0, full: 0 };
    for row in rows {
        let words: Vec<&str> = row.sentence.split_whitespace().collect();
        let context = words.iter().position(|word| *word == "at").and_then(|index| words.get(index + 1)).copied().unwrap_or("");
        let marker = if words.iter().any(|word| *word == "not") { "not" } else { "is" };
        let outcome = words.iter().position(|word| *word == marker).and_then(|index| words.get(index + 1)).copied().unwrap_or("");
        let relation = if marker == "not" { "is not" } else { "is" };
        let entity = words.iter().copied().find(|word| *word != context && *word != outcome && *word != "at" && *word != "is" && *word != "not").unwrap_or("");
        if entity == row.entity { bag.entity += 1; }
        if context == row.context { bag.context += 1; }
        if relation == row.relation { bag.relation += 1; }
        if outcome == row.outcome { bag.outcome += 1; }
        if entity == row.entity && context == row.context && outcome == row.outcome && relation == row.relation { bag.full += 1; }
    }
    bag
}

fn show(bag: &Bag, total: usize) -> String {
    format!("entity {}/{total} context {}/{total} relation {}/{total} outcome {}/{total} full {}/{total}", bag.entity, bag.context, bag.relation, bag.outcome, bag.full)
}

fn shuffled(rows: &[SpanRow], seed: u64) -> Vec<SpanRow> {
    let mut copy = rows.to_vec();
    copy.shuffle(&mut StdRng::seed_from_u64(seed));
    copy
}

fn load_lesson(path: &Path) -> Result<Vec<SpanRow>> {
    let mut rows = Vec::new();
    for line in std::fs::read_to_string(path)?.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let mut parts = line.split('\t');
        let sentence = parts.next().unwrap_or("").to_string();
        let entity = parts.next().unwrap_or("").to_string();
        let context = parts.next().unwrap_or("").to_string();
        let outcome = parts.next().unwrap_or("").to_string();
        if sentence.is_empty() || entity.is_empty() { bail!("a lesson line was incomplete") }
        rows.push(SpanRow { sentence, entity, context, outcome });
    }
    if rows.is_empty() { bail!("there was no lesson") }
    Ok(rows)
}

fn load_gold(path: &Path) -> Result<Vec<Gold>> {
    let mut rows = Vec::new();
    for line in std::fs::read_to_string(path)?.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let mut parts = line.split('\t');
        let sentence = parts.next().unwrap_or("").to_string();
        let entity = parts.next().unwrap_or("").to_string();
        let context = parts.next().unwrap_or("").to_string();
        let relation = parts.next().unwrap_or("").to_string();
        let outcome = parts.next().unwrap_or("").to_string();
        let kind = parts.next().unwrap_or("").to_string();
        if sentence.is_empty() || kind.is_empty() { bail!("a score line was incomplete") }
        rows.push(Gold { sentence, entity, context, relation, outcome, kind });
    }
    Ok(rows)
}

fn copy_tree(from: &Path, to: &Path) -> Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let path = entry?.path();
        let name = path.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?;
        if path.is_dir() { copy_tree(&path, &to.join(name))?; }
        else { std::fs::copy(&path, to.join(name))?; }
    }
    Ok(())
}

fn spawn(exe: &Path, root: &Path, command: &str) -> Result<String> {
    let child = std::process::Command::new(exe).arg(command).current_dir(root).output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
    if !child.status.success() { bail!("{command} failed: {text}") }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::read;
    use super::reload;
    use std::path::Path;

    #[test]
    fn constraints_keep_the_locked_reader_and_reload() {
        let root = std::env::temp_dir().join(format!("maslow_v0175_bound_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        crate::form::copy_tree(&crate_root.join("examples").join("bound"), &root.join("bound")).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(crate::compiler::write_untrained_local(&checkpoint).unwrap(), crate::foundation::LEADING_PARAMETERS);
        let before = std::fs::read(&checkpoint).unwrap();
        read(&root).unwrap();
        assert_eq!(std::fs::read(&checkpoint).unwrap(), before);
        std::fs::remove_file(&checkpoint).unwrap();
        reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
