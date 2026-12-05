//! v0.10.76. The mask stays the candidate.
//! Training and readout masks are scored apart. Greedy assignment is compared
//! with a joint maximum over distinct spans. Uncertain reads abstain.
//! No parameter is added.

use crate::acquire::find_checkpoint;
use crate::compiler::{train_anchored, train_constrained, trained_sentences, Assign, BoundRead, LocalModel, SpanRow};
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
const MEMORY: &str = "maslow_v0176.json";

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
    entity_wrong: usize,
    entity_abstain: usize,
    context_wrong: usize,
    context_abstain: usize,
}

struct View {
    name: &'static str,
    weights: &'static str,
    mask: bool,
    assign: Assign,
}

const VIEWS: [View; 8] = [
    View { name: "pool", weights: "pool", mask: false, assign: Assign::Independent },
    View { name: "mask-read", weights: "pool", mask: true, assign: Assign::Independent },
    View { name: "mask-train", weights: "mask", mask: false, assign: Assign::Independent },
    View { name: "mask-both", weights: "mask", mask: true, assign: Assign::Independent },
    View { name: "greedy", weights: "mask", mask: true, assign: Assign::Greedy },
    View { name: "joint", weights: "mask", mask: true, assign: Assign::Joint },
    View { name: "abstain", weights: "mask", mask: true, assign: Assign::Abstain },
    View { name: "mixed", weights: "mixed", mask: true, assign: Assign::Independent },
];

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v0176_bind");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&dir.join("examples").join("bind"), &root.join("bind"))?;
    let stored = root.join(checkpoint.file_name().unwrap());
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let exe = std::env::current_exe()?;
    println!("=== BIND v0.10.76 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    let read = spawn(&exe, &root, "bind-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before { bail!("the reader checkpoint changed") }
    if !read.contains("PASS: the bind read held.") { bail!("bind read did not hold") }
    let reload = spawn(&exe, &root, "bind-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the bind reload held.") { bail!("bind reload did not hold") }
    println!("PASS: the bind protocol held. An assignment is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    let varied = load_lesson(&dir.join("bind").join("varied.tsv"))?;
    let mixed = load_lesson(&dir.join("bind").join("mixed.tsv"))?;
    let gold = load_gold(&dir.join("bind").join("score.txt"))?;
    let clear: Vec<&Gold> = gold.iter().filter(|row| row.kind == "clear").collect();
    let apart: Vec<&Gold> = gold.iter().filter(|row| row.kind == "apart").collect();
    let unseen: Vec<&Gold> = gold.iter().filter(|row| row.kind == "unseen").collect();
    if clear.len() != 12 || apart.len() != 6 || unseen.len() != 6 { bail!("the bind split moved") }
    check_lessons(&varied, &mixed, &clear, &apart, &unseen)?;
    if anchor_full(&clear) != clear.len() { bail!("the anchor rule missed a clear sentence") }
    if anchor_full(&unseen) == unseen.len() { bail!("the unseen sentences did not break the anchor") }
    println!("sentences 12. unseen 6. seeds are shuffles, not 36 sentences. updates {STEPS}. abstain below 0.50 or within 0.15. parameters added 0.");
    println!("anchor clear full 12/12. anchor unseen full {}/6.", anchor_full(&unseen));
    let mut best_full = 0usize;
    let mut beats_mask = [0usize; 8];
    let mut mask_full = [0usize; 3];
    let mut read_beats_pool = 0usize;
    let mut train_beats_pool = 0usize;
    for (seed_index, seed) in SEEDS.iter().copied().enumerate() {
        let pool_path = dir.join(format!("maslow_v0176_pool_{seed}.safetensors"));
        let mask_path = dir.join(format!("maslow_v0176_mask_{seed}.safetensors"));
        let mixed_path = dir.join(format!("maslow_v0176_mixed_{seed}.safetensors"));
        let pool_wall = train_one(&path, &pool_path, &shuffled(&varied, seed), false)?;
        let mask_wall = train_one(&path, &mask_path, &shuffled(&varied, seed), true)?;
        let mixed_wall = train_one(&path, &mixed_path, &shuffled(&mixed, seed), true)?;
        println!("seed {seed} pool-weights updates {STEPS} wall {pool_wall} ms. mask-weights updates {STEPS} wall {mask_wall} ms. mixed-weights updates {STEPS} wall {mixed_wall} ms.");
        let pool = LocalModel::open(&pool_path)?;
        let mask = LocalModel::open(&mask_path)?;
        let mixed_model = LocalModel::open(&mixed_path)?;
        let mut bags = Vec::new();
        for view in VIEWS {
            let model = match view.weights { "pool" => &pool, "mask" => &mask, _ => &mixed_model };
            let (bag, reads) = score_model(model, &clear, view.mask, view.assign)?;
            check_view(&view, &reads)?;
            if view.name == "mask-both" { mask_full[seed_index] = bag.full; }
            best_full = best_full.max(bag.full);
            println!("seed {seed} {} {}", view.name, show(&bag, clear.len()));
            if seed == SEEDS[0] && matches!(view.name, "mask-both" | "greedy" | "joint") {
                for (row, read) in clear.iter().zip(reads.iter()) {
                    if read.entity == row.entity && read.context == row.context && read.outcome == row.outcome { continue; }
                    println!("seed {seed} {} miss `{}` chose {}/{}/{} mass {:.2}/{:.2}/{:.2}", view.name, row.sentence, read.entity, read.context, read.outcome, read.entity_mass, read.context_mass, read.outcome_mass);
                }
            }
            if seed == SEEDS[0] && view.name == "abstain" {
                for (row, read) in clear.iter().zip(reads.iter()) {
                    if read.entity_abstain || read.context_abstain || read.outcome_abstain {
                        println!("seed {seed} abstain `{}` entity {} {:.2} context {} {:.2} outcome {} {:.2}", row.sentence, flag(read.entity_abstain), read.entity_mass, flag(read.context_abstain), read.context_mass, flag(read.outcome_abstain), read.outcome_mass);
                    }
                }
            }
            let apart_bag = score_model(model, &apart, view.mask, view.assign)?.0;
            let unseen_bag = score_model(model, &unseen, view.mask, view.assign)?.0;
            if matches!(view.name, "pool" | "mask-both" | "joint" | "mixed" | "abstain") {
                println!("seed {seed} {} apart {} unseen {}", view.name, show(&apart_bag, apart.len()), show(&unseen_bag, unseen.len()));
            }
            bags.push(bag);
        }
        for (index, view) in VIEWS.iter().enumerate() {
            if view.name != "mask-both" && bags[index].full > mask_full[seed_index] { beats_mask[index] += 1; }
        }
        if bags[1].full > bags[0].full { read_beats_pool += 1; }
        if bags[2].full > bags[0].full { train_beats_pool += 1; }
        for file in [&pool_path, &mask_path, &mixed_path] { std::fs::remove_file(file)?; }
    }
    if std::fs::read(&path)? != before { bail!("the reader checkpoint changed") }
    keep_evidence(dir)?;
    println!("greedy beats mask-both on {} of 3 seeds. joint beats mask-both on {} of 3 seeds. mixed beats mask-both on {} of 3 seeds.", beats_mask[4], beats_mask[5], beats_mask[7]);
    println!("mask-read beats the unmasked pool on {read_beats_pool} of 3 seeds. mask-train beats the unmasked pool on {train_beats_pool} of 3 seeds.");
    println!("above anchor {}. best full {best_full}/12. neural admitted 0. leading bytes unchanged true. parameters {LEADING_PARAMETERS}.", best_full > 12);
    println!("PASS: the bind read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let session = Session::load(&dir.join(MEMORY))?;
    let stored = std::fs::read_to_string(dir.join(MEMORY))?;
    if session.standing("n9001", "dawn", "is", "hot") != Some("consistent") || stored.contains("\"neural\"") || stored.contains("beaker") {
        bail!("the reloaded ledger did not keep the separation")
    }
    println!("evidence retained true. neural facts stored false. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the bind reload held.");
    Ok(())
}

fn train_one(source: &Path, dest: &Path, rows: &[SpanRow], mask: bool) -> Result<u128> {
    let started = Instant::now();
    let note = if mask { train_constrained(source, dest, rows, STEPS, true, false)? } else { train_anchored(source, dest, rows, STEPS)? };
    if !note.source_unchanged || note.parameters != LEADING_PARAMETERS || note.steps != STEPS { bail!("a side file wrote the leading checkpoint or changed the size") }
    Ok(started.elapsed().as_millis())
}

fn check_view(view: &View, reads: &[BoundRead]) -> Result<()> {
    for read in reads {
        let words = [&read.entity, &read.context, &read.outcome];
        if view.mask {
            for word in words {
                if word == "at" || word == "is" || word == "not" { bail!("a masked pointer landed on a function word") }
            }
        }
        if matches!(view.assign, Assign::Greedy | Assign::Joint) {
            let filled: Vec<&str> = words.iter().map(|word| word.as_str()).filter(|word| !word.is_empty()).collect();
            if filled.len() != filled.iter().collect::<BTreeSet<_>>().len() { bail!("an assignment repeated a span") }
        }
        if view.assign == Assign::Abstain {
            let filled: Vec<&str> = words.iter().map(|word| word.as_str()).filter(|word| !word.is_empty()).collect();
            if filled.len() != filled.iter().collect::<BTreeSet<_>>().len() { bail!("an abstaining read still repeated a span") }
        }
    }
    Ok(())
}

fn score_model(model: &LocalModel, rows: &[&Gold], mask: bool, assign: Assign) -> Result<(Bag, Vec<BoundRead>)> {
    let mut bag = Bag { entity: 0, context: 0, relation: 0, outcome: 0, full: 0, entity_wrong: 0, entity_abstain: 0, context_wrong: 0, context_abstain: 0 };
    let mut reads = Vec::new();
    for row in rows {
        let read = model.point_assign(&row.sentence, mask, assign)?;
        if read.entity_abstain { bag.entity_abstain += 1; }
        else if read.entity == row.entity { bag.entity += 1; }
        else { bag.entity_wrong += 1; }
        if read.context_abstain { bag.context_abstain += 1; }
        else if read.context == row.context { bag.context += 1; }
        else { bag.context_wrong += 1; }
        let relation_ok = read.relation == row.relation || (row.relation == "absent" && read.relation.is_empty());
        if relation_ok { bag.relation += 1; }
        if !read.outcome_abstain && read.outcome == row.outcome { bag.outcome += 1; }
        if !read.entity_abstain && !read.context_abstain && !read.outcome_abstain && read.entity == row.entity && read.context == row.context && read.outcome == row.outcome && relation_ok {
            bag.full += 1;
        }
        reads.push(read);
    }
    Ok((bag, reads))
}

fn check_lessons(varied: &[SpanRow], mixed: &[SpanRow], clear: &[&Gold], apart: &[&Gold], unseen: &[&Gold]) -> Result<()> {
    let trained: BTreeSet<&str> = trained_sentences().into_iter().collect();
    let lesson_words: BTreeSet<&str> = varied.iter().chain(mixed.iter()).flat_map(|row| row.sentence.split_whitespace()).collect();
    for row in varied.iter().chain(mixed.iter()) {
        if row.sentence.len() > 32 || trained.contains(row.sentence.as_str()) { bail!("a lesson sentence did not fit") }
    }
    for row in clear.iter().chain(apart.iter()).chain(unseen.iter()) {
        for word in [&row.entity, &row.context, &row.outcome] {
            if lesson_words.contains(word.as_str()) { bail!("a held-out word was in the lesson") }
        }
    }
    let negations = mixed.iter().filter(|row| row.sentence.contains(" is not ")).count();
    if negations * 2 != mixed.len() { bail!("the mixed lesson was not balanced") }
    let outcome_last = mixed.iter().filter(|row| row.sentence.split_whitespace().last() == Some(row.outcome.as_str())).count();
    if outcome_last == 0 || outcome_last == mixed.len() { bail!("the mixed lesson did not relocate a role") }
    if unseen.iter().any(|row| row.sentence.split_whitespace().any(|word| word == "at")) { bail!("an unseen sentence used the trained marker") }
    Ok(())
}

fn anchor_full(rows: &[&Gold]) -> usize {
    rows.iter().filter(|row| {
        let words: Vec<&str> = row.sentence.split_whitespace().collect();
        let context = words.iter().position(|word| *word == "at").and_then(|index| words.get(index + 1)).copied().unwrap_or("");
        let marker = if words.iter().any(|word| *word == "not") { "not" } else if words.iter().any(|word| *word == "is") { "is" } else { "" };
        let outcome = if marker.is_empty() { "" } else { words.iter().position(|word| *word == marker).and_then(|index| words.get(index + 1)).copied().unwrap_or("") };
        let relation = if marker == "not" { "is not" } else if marker == "is" { "is" } else { "" };
        let entity = words.iter().copied().find(|word| *word != context && *word != outcome && *word != "at" && *word != "is" && *word != "not").unwrap_or("");
        entity == row.entity && context == row.context && outcome == row.outcome && relation == row.relation
    }).count()
}

fn show(bag: &Bag, total: usize) -> String {
    format!("entity {}/{total} wrong {} abstain {} context {}/{total} wrong {} abstain {} relation {}/{total} outcome {}/{total} full {}/{total}", bag.entity, bag.entity_wrong, bag.entity_abstain, bag.context, bag.context_wrong, bag.context_abstain, bag.relation, bag.outcome, bag.full)
}

fn flag(abstain: bool) -> &'static str { if abstain { "held" } else { "kept" } }

fn keep_evidence(dir: &Path) -> Result<()> {
    let mut evidence = Session::blank();
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir.join("bind").join("ledger"))? {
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
    if stored.contains("\"neural\"") || stored.contains("beaker") { bail!("a neural proposal entered the ledger") }
    Ok(())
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
    fn binding_keeps_the_locked_reader_and_reloads() {
        let root = std::env::temp_dir().join(format!("maslow_v0176_bind_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        crate::form::copy_tree(&crate_root.join("examples").join("bind"), &root.join("bind")).unwrap();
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
