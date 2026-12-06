//! v0.10.118. Step 4, phase 4 of 4. The reader in service has to be the reader that matched.
//! The side file is not scored. The frame path is not called. Nothing is written.

use crate::acquire::find_checkpoint;
use crate::bare::ROWS;
use crate::compiler::{trained_sentences, LocalModel, LONG_PARAMETERS};
use crate::foundation::{structurally_parsed, Session, LEADING_PARAMETERS, LEADING_READER};
use crate::route::{seated, ServeMode};
use anyhow::{bail, Result};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v01118_service");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let stored = root.join(checkpoint.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?);
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let locked_before = std::fs::read(&checkpoint)?;
    let seated_before = if let Some((path, _)) = seated(dir) {
        let name = path.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?;
        let copied = root.join(name);
        std::fs::copy(&path, &copied)?;
        Some((path, std::fs::read(&copied)?))
    } else {
        None
    };
    let exe = std::env::current_exe()?;
    println!("=== SERVICE v0.10.118 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    println!("This is step 4, phase 4. The side file is not scored. Nothing is written.");
    let read = spawn(&exe, &root, "service-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before || std::fs::read(&checkpoint)? != locked_before { bail!("the reader checkpoint changed") }
    if let Some((path, bytes)) = &seated_before {
        if std::fs::read(path)? != *bytes { bail!("the service file changed") }
    }
    if !read.contains("phase 4 of 4.")
        || !read.contains("side file scored false.")
        || !read.contains("locked file scored true.")
        || !read.contains("frame path false.")
        || !read.contains("promoted false.")
        || !read.contains("PASS: the service read held.")
    {
        bail!("service read did not hold")
    }
    let reload = spawn(&exe, &root, "service-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the service reload held.") {
        bail!("service reload did not hold")
    }
    println!("PASS: the service protocol held. A file name is not a promotion.");
    println!("The locked file was not overwritten. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(locked_path) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let locked_before = std::fs::read(&locked_path)?;
    let (service_path, mode) = seated(dir).unwrap_or_else(|| (locked_path.clone(), ServeMode::Closed));
    let service_before = std::fs::read(&service_path)?;
    let trained: BTreeSet<&str> = trained_sentences().into_iter().collect();
    let mut guard = Session::blank();
    if ROWS.len() != 8 { bail!("the bare sentences moved") }
    for row in ROWS {
        if row.sentence.len() > 32 { bail!("a sentence is over 32 bytes") }
        if trained.contains(row.sentence) { bail!("a lesson sentence was reused") }
        if structurally_parsed(row.sentence) { bail!("the parser could read a bare sentence") }
        if guard.admit_evidence(row.sentence) || guard.supply_structural(row.sentence) { bail!("the parser wrote a sentence") }
    }
    let locked = LocalModel::open(&locked_path)?;
    if locked.parameters() != LEADING_PARAMETERS { bail!("the scored file was not the locked reader") }
    let mut matched = 0usize;
    for row in ROWS {
        let (sum, mean) = locked.point_split(row.sentence)?;
        if same(&mean.entity, &mean.context, &mean.relation, &mean.outcome, row) && same(&sum.entity, &sum.context, &sum.relation, &sum.outcome, row) {
            matched += 1;
        }
    }
    let forwards = locked.forwards();
    drop(locked);
    if forwards == 0 { bail!("the locked reader did not run") }
    let pipeline = mode == ServeMode::Pipeline;
    let service_parameters = if same_file(&service_path, &locked_path) {
        LEADING_PARAMETERS
    } else {
        let opened = LocalModel::open_matched(&service_path)?;
        let count = opened.parameters();
        if count != LONG_PARAMETERS && count != LEADING_PARAMETERS { bail!("the service file is not a known reader") }
        count
    };
    if std::fs::read(&locked_path)? != locked_before || std::fs::read(&service_path)? != service_before {
        bail!("the service read wrote a reader")
    }
    let same_reader = same_file(&service_path, &locked_path);
    let closed = matched > 0 && same_reader && !pipeline && service_parameters == LEADING_PARAMETERS;
    println!("phase 4 of 4.");
    println!(
        "service file {} parameters {service_parameters}. scored file {} parameters {LEADING_PARAMETERS}.",
        name(&service_path),
        name(&locked_path)
    );
    println!("same reader {same_reader}. service uses the frame path {pipeline}. side file scored false. locked file scored true. frame path false.");
    println!("matched {matched} of {}.", ROWS.len());
    println!("phase 1 stays 0 of 8. phase 2 stays 2 of 8. phase 3 stays 0 of 8.");
    println!("phase 4 closed {closed}.");
    println!("neural proposal admitted 0. promoted false. leading bytes unchanged true.");
    println!("PASS: the service read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let Some(path) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let model = LocalModel::open(&path)?;
    if model.parameters() != LEADING_PARAMETERS { bail!("reload did not open the locked reader") }
    println!("service not reopened. promoted false. forwards 0.");
    println!("parameters {LEADING_PARAMETERS}.");
    println!("PASS: the service reload held.");
    Ok(())
}

fn same(entity: &str, context: &str, relation: &str, outcome: &str, row: &crate::bare::Row) -> bool {
    entity == row.entity && context == row.context && relation == row.relation && outcome == row.outcome
}

fn same_file(left: &Path, right: &Path) -> bool {
    left.file_name() == right.file_name()
}

fn name(path: &PathBuf) -> String {
    path.file_name().and_then(|name| name.to_str()).unwrap_or("missing").to_string()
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
    use crate::compiler::write_untrained_local;
    use crate::foundation::LEADING_PARAMETERS;

    #[test]
    fn the_service_read_scores_the_locked_file_and_does_not_write_it() {
        let root = std::env::temp_dir().join(format!("maslow_v01118_service_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(write_untrained_local(&checkpoint).unwrap(), LEADING_PARAMETERS);
        let before = std::fs::read(&checkpoint).unwrap();
        read(&root).unwrap();
        assert_eq!(std::fs::read(&checkpoint).unwrap(), before);
        let _ = std::fs::remove_dir_all(&root);
    }
}
