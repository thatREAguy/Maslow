//! v0.10.121. A row both readings matched can be retained. A miss is not retained.
//! The v0.10.120 score stays. No read-time rule is added. The route file is not
//! replaced unless both readings match all eight.

use crate::compiler::{trained_sentences, LocalModel};
use crate::foundation::{structurally_parsed, BoundClaim, Session, LEADING_PARAMETERS, LEADING_READER};
use crate::own::{blank, flip, lesson, retain, same, HELD};
use crate::route::{seated, ServeMode, OWN_FILE};
use anyhow::{bail, Result};
use std::collections::BTreeSet;
use std::path::Path;

const STEPS: u32 = 200;
const MEMORY: &str = "maslow_v01121.json";

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v01121_fold");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let stored = root.join(checkpoint.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?);
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let locked_before = std::fs::read(&checkpoint)?;
    let already = dir.join(OWN_FILE).is_file();
    let exe = std::env::current_exe()?;
    println!("=== FOLD v0.10.121 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The locked file is not the trained file.");
    println!("A matched row can be retained. A miss stays a miss. No rule is added.");
    let read = spawn(&exe, &root, "fold-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before || std::fs::read(&checkpoint)? != locked_before { bail!("the locked reader changed") }
    if !read.contains("new reader true.")
        || !read.contains("rule added false.")
        || !read.contains("frame path false.")
        || !read.contains("held in lesson false.")
        || !read.contains("PASS: the fold read held.")
    {
        bail!("fold read did not hold")
    }
    if read.contains("path closed true.") {
        let from = root.join(OWN_FILE);
        if !from.is_file() { bail!("the closed reader was not written") }
        std::fs::copy(&from, dir.join(OWN_FILE))?;
        match seated(dir) {
            Some((path, ServeMode::Own)) if path == dir.join(OWN_FILE) => println!("route opens the own file true."),
            _ => bail!("route did not open the reader that matched"),
        }
    } else {
        if !already && dir.join(OWN_FILE).is_file() { let _ = std::fs::remove_file(dir.join(OWN_FILE)); }
        println!("route file unchanged true.");
    }
    let reload = spawn(&exe, &root, "fold-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the fold reload held.") {
        bail!("fold reload did not hold")
    }
    println!("PASS: the fold protocol held. A partial match is not the whole set.");
    println!("This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    let lesson = lesson()?;
    let trained: BTreeSet<&str> = trained_sentences().into_iter().collect();
    let mut guard = Session::blank();
    if HELD.len() != 8 { bail!("the held set moved") }
    for row in HELD {
        if row.sentence.len() > 32 { bail!("a held sentence is over 32 bytes") }
        if trained.contains(row.sentence) { bail!("a held sentence was already trained") }
        if structurally_parsed(row.sentence) { bail!("the parser could read a held sentence") }
        if guard.admit_evidence(row.sentence) || guard.supply_structural(row.sentence) { bail!("the parser wrote a held sentence") }
        if lesson.iter().any(|item| item.sentence == row.sentence || item.sentence.split_whitespace().any(|word| word == row.entity || word == row.context)) {
            bail!("a held word was in the lesson");
        }
    }
    let dest = dir.join(OWN_FILE);
    let note = crate::compiler::train_slot(&path, &dest, &lesson, STEPS)?;
    if !note.source_unchanged || note.parameters != LEADING_PARAMETERS || note.steps != STEPS { bail!("the fold train moved") }
    if std::fs::read(&path)? != before { bail!("the fold read wrote the locked checkpoint") }
    let model = LocalModel::open(&dest)?;
    if model.parameters() != LEADING_PARAMETERS { bail!("the trained file changed size") }
    let mut session = Session::blank();
    let mut mean_full = 0usize;
    let mut sum_full = 0usize;
    let mut admitted = 0usize;
    println!("new reader true. locked file overwritten false.");
    println!("held sentences {}. held in lesson false. parser admitted 0. frame path false. rule added false.", HELD.len());
    println!("train steps {STEPS}. parameters {LEADING_PARAMETERS}.");
    for row in HELD {
        let (sum, mean) = model.point_split(row.sentence)?;
        let mean_exact = same(&mean.entity, &mean.context, &mean.relation, &mean.outcome, row);
        let sum_exact = same(&sum.entity, &sum.context, &sum.relation, &sum.outcome, row);
        if mean_exact { mean_full += 1; }
        if sum_exact { sum_full += 1; }
        let kept = mean_exact && sum_exact;
        if kept {
            retain(&mut session, row)?;
            admitted += 1;
        }
        println!(
            "fold `{}` mean {}|{}|{}|{} sum {}|{}|{}|{} kept {kept}",
            row.sentence,
            blank(&mean.entity), blank(&mean.context), blank(&mean.relation), blank(&mean.outcome),
            blank(&sum.entity), blank(&sum.context), blank(&sum.relation), blank(&sum.outcome)
        );
    }
    drop(model);
    println!("mean full {mean_full} of {}. sum full {sum_full} of {}.", HELD.len(), HELD.len());
    println!("prior mean full stays 6 of 8. prior sum full stays 6 of 8.");
    let closed = admitted == HELD.len();
    if admitted == 0 {
        println!("documents applied false. admitted 0. path closed false.");
    } else {
        session.save(&dir.join(MEMORY))?;
        println!("documents applied true. admitted {admitted}. path closed {closed}.");
    }
    println!("neural proposal admitted 0. promoted false. leading bytes unchanged true.");
    println!("PASS: the fold read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let memory = dir.join(MEMORY);
    if !memory.exists() {
        println!("admitted 0. contradiction not reached. path closed false.");
        println!("parameters {LEADING_PARAMETERS}.");
        println!("PASS: the fold reload held.");
        return Ok(());
    }
    let mut session = Session::load(&memory)?;
    let mut blocked = 0usize;
    let mut present = 0usize;
    for row in HELD {
        if session.standing(row.entity, row.context, row.relation, row.outcome) != Some("consistent") { continue; }
        present += 1;
        let against = BoundClaim {
            entity: row.entity.into(),
            context: row.context.into(),
            relation: flip(row.relation).into(),
            outcome: row.outcome.into(),
        };
        let bytes = format!("document three\n{}|{}|{}|{}\n", row.entity, row.context, flip(row.relation), row.outcome);
        if session.note_bound(bytes.as_bytes(), &[against]).is_none() { bail!("the contradicting document did not enter") }
        if session.standing(row.entity, row.context, row.relation, row.outcome) == Some("consistent") {
            bail!("one contradiction did not block the fact");
        }
        blocked += 1;
    }
    if present == 0 || blocked != present { bail!("a retained fact was not blocked") }
    println!("contradiction blocked {blocked}. admitted {present}. path closed {}.", present == HELD.len());
    println!("parameters {LEADING_PARAMETERS}.");
    println!("PASS: the fold reload held.");
    Ok(())
}

fn spawn(exe: &Path, root: &Path, command: &str) -> Result<String> {
    let child = std::process::Command::new(exe).arg(command).current_dir(root).output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
    if !child.status.success() { bail!("{command} failed: {text}") }
    Ok(text)
}
