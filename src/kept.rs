//! v0.10.117. Step 4, phase 3 of 4. A matched own reading, then two documents.
//! A miss is not admitted. The frame path is not used. A derived sentence is not a witness.

use crate::bare::ROWS;
use crate::compiler::{trained_sentences, LocalModel};
use crate::foundation::{BoundClaim, Session, LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use std::collections::BTreeSet;
use std::path::Path;

const MEMORY: &str = "maslow_v01117.json";

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v01117_kept");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let stored = root.join(checkpoint.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?);
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let locked_before = std::fs::read(&checkpoint)?;
    let exe = std::env::current_exe()?;
    println!("=== KEPT v0.10.117 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    println!("This is step 4, phase 3. A miss is not a fact. Phase 4 is not this command.");
    let read = spawn(&exe, &root, "kept-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before || std::fs::read(&checkpoint)? != locked_before { bail!("the reader checkpoint changed") }
    if !read.contains("phase 3 of 4.")
        || !read.contains("parser admitted 0.")
        || !read.contains("frame path false.")
        || !read.contains("derived counted false.")
        || !read.contains("phase 4 not run.")
        || !read.contains("PASS: the kept read held.")
    {
        bail!("kept read did not hold")
    }
    let reload = spawn(&exe, &root, "kept-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the kept reload held.") {
        bail!("kept reload did not hold")
    }
    println!("PASS: the kept protocol held. A miss is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    let trained: BTreeSet<&str> = trained_sentences().into_iter().collect();
    let mut guard = Session::blank();
    if ROWS.len() != 8 { bail!("the bare sentences moved") }
    for row in ROWS {
        if row.sentence.len() > 32 { bail!("a sentence is over 32 bytes") }
        if trained.contains(row.sentence) { bail!("a lesson sentence was reused") }
        if crate::foundation::structurally_parsed(row.sentence) { bail!("the parser could read a bare sentence") }
        if guard.admit_evidence(row.sentence) || guard.supply_structural(row.sentence) { bail!("the parser wrote a sentence") }
    }
    let model = LocalModel::open(&path)?;
    if model.parameters() != LEADING_PARAMETERS { bail!("the scored file was not the locked reader") }
    let mut matched = Vec::new();
    println!("phase 3 of 4. phase 4 not run.");
    println!("sentences {}. parser admitted 0. frame path false. derived counted false.", ROWS.len());
    for row in ROWS {
        let (sum, mean) = model.point_split(row.sentence)?;
        let exact = same(&mean.entity, &mean.context, &mean.relation, &mean.outcome, row) && same(&sum.entity, &sum.context, &sum.relation, &sum.outcome, row);
        if exact { matched.push(row); }
        println!("kept `{}` matched {exact}", row.sentence);
    }
    let forwards = model.forwards();
    drop(model);
    if forwards == 0 { bail!("the reader did not run") }
    if std::fs::read(&path)? != before { bail!("the kept read wrote the leading checkpoint") }
    println!("matched {} of {}.", matched.len(), ROWS.len());
    if matched.is_empty() {
        println!("documents applied false. admitted 0. phase 3 closed false.");
        println!("phase 1 stays 0 of 8. phase 2 stays 2 of 8.");
        println!("neural proposal admitted 0. promoted false. leading bytes unchanged true.");
        println!("PASS: the kept read held.");
        return Ok(());
    }
    let mut session = Session::blank();
    for row in &matched {
        retain(&mut session, row)?;
    }
    let admitted = matched.len();
    for row in ROWS {
        if matched.iter().any(|found| found.sentence == row.sentence) { continue; }
        if session.standing(row.entity, row.context, row.relation, row.outcome).is_some() {
            bail!("a miss was admitted");
        }
    }
    session.save(&dir.join(MEMORY))?;
    println!("documents applied true. admitted {admitted}. phase 3 closed true.");
    println!("phase 1 stays 0 of 8. phase 2 stays 2 of 8.");
    println!("neural proposal admitted 0. promoted false. leading bytes unchanged true.");
    println!("PASS: the kept read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let memory = dir.join(MEMORY);
    if !memory.exists() {
        println!("admitted 0. contradiction not reached. phase 3 closed false.");
        println!("parameters {LEADING_PARAMETERS}.");
        println!("PASS: the kept reload held.");
        return Ok(());
    }
    let mut session = Session::load(&memory)?;
    let mut blocked = 0usize;
    for row in ROWS {
        if session.standing(row.entity, row.context, row.relation, row.outcome) != Some("consistent") { continue; }
        let against = BoundClaim {
            entity: row.entity.into(),
            context: row.context.into(),
            relation: flip(row.relation).into(),
            outcome: row.outcome.into(),
        };
        let bytes = format!("document three\n{against}\n", against = format!("{}|{}|{}|{}", row.entity, row.context, flip(row.relation), row.outcome));
        if session.note_bound(bytes.as_bytes(), &[against]).is_none() { bail!("the contradicting document did not enter") }
        if session.standing(row.entity, row.context, row.relation, row.outcome) == Some("consistent") {
            bail!("one contradiction did not block the fact");
        }
        blocked += 1;
    }
    if blocked == 0 { bail!("reload found no consistent fact") }
    println!("contradiction blocked {blocked}. phase 3 closed true.");
    println!("parameters {LEADING_PARAMETERS}.");
    println!("PASS: the kept reload held.");
    Ok(())
}

fn retain(session: &mut Session, row: &crate::bare::Row) -> Result<()> {
    let claim = || BoundClaim { entity: row.entity.into(), context: row.context.into(), relation: row.relation.into(), outcome: row.outcome.into() };
    let one = format!("document one\n{}\n", row.sentence);
    let two = format!("document two\n{}\n", row.sentence);
    if session.note_bound(one.as_bytes(), &[claim()]).is_none() { bail!("the first document did not enter") }
    if session.standing(row.entity, row.context, row.relation, row.outcome) == Some("consistent") { bail!("one witness was enough") }
    if session.note_bound(one.as_bytes(), &[claim()]).is_some() { bail!("a copy counted") }
    if session.note_bound(two.as_bytes(), &[claim()]).is_none() { bail!("the second document did not enter") }
    if session.standing(row.entity, row.context, row.relation, row.outcome) != Some("consistent") { bail!("two documents did not make the fact consistent") }
    Ok(())
}

fn same(entity: &str, context: &str, relation: &str, outcome: &str, row: &crate::bare::Row) -> bool {
    entity == row.entity && context == row.context && relation == row.relation && outcome == row.outcome
}

fn flip(relation: &str) -> &'static str {
    if relation == "is" { "is not" } else { "is" }
}

fn spawn(exe: &Path, root: &Path, command: &str) -> Result<String> {
    let child = std::process::Command::new(exe).arg(command).current_dir(root).output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
    if !child.status.success() { bail!("{command} failed: {text}") }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::{read, retain};
    use crate::bare::ROWS;
    use crate::compiler::write_untrained_local;
    use crate::foundation::{Session, LEADING_PARAMETERS};

    #[test]
    fn two_documents_keep_a_matched_reading_and_a_copy_does_not() {
        let mut session = Session::blank();
        let row = &ROWS[0];
        retain(&mut session, row).unwrap();
        assert_eq!(session.standing(row.entity, row.context, row.relation, row.outcome), Some("consistent"));
    }

    #[test]
    fn the_kept_read_does_not_write_the_locked_reader() {
        let root = std::env::temp_dir().join(format!("maslow_v01117_kept_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(write_untrained_local(&checkpoint).unwrap(), LEADING_PARAMETERS);
        let before = std::fs::read(&checkpoint).unwrap();
        read(&root).unwrap();
        assert_eq!(std::fs::read(&checkpoint).unwrap(), before);
        assert!(!root.join("maslow_v01117.json").exists());
        let _ = std::fs::remove_dir_all(&root);
    }
}
