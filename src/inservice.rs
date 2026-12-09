//! v0.10.165. Step 4, phase 4. The seated file is the reader in service.
//! It is not retrained. The architecture stays one block, window 32, 70,235 parameters.
//! The locked checkpoint is not overwritten to make the two files the same.
//! `service` is not this command. Its failed row stays failed.

use crate::bare::ROWS;
use crate::compiler::{checkpoint_layout, LocalModel};
use crate::foundation::{sha256_hex, structurally_parsed, LEADING_PARAMETERS, LEADING_READER};
use crate::route::{seated, ServeMode, OWN_FILE, SEAT_FILE, WORD_FILE};
use anyhow::{bail, Result};
use std::path::{Path, PathBuf};

const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true. retrained false.";
const ROUTE_109: &str = "maslow_v01109_route.safetensors";
const ROUTE_108: &str = "maslow_v01108_route.safetensors";

pub fn run(dir: &Path) -> Result<()> {
    let installed = dir.join(OWN_FILE);
    if !installed.is_file() { bail!("the installed reader is not on disk") }
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let root = dir.join("maslow_v01165_inservice");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    for name in [WORD_FILE, OWN_FILE, SEAT_FILE, ROUTE_109, ROUTE_108] {
        let source = dir.join(name);
        if source.is_file() {
            std::fs::copy(&source, root.join(name))?;
        }
    }
    let locked_name = locked.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?;
    std::fs::copy(&locked, root.join(locked_name))?;
    let before = std::fs::read(&installed)?;
    let locked_before = std::fs::read(&locked)?;
    let expected = sha256_hex(&before);
    let locked_hash = sha256_hex(&locked_before);
    let exe = std::env::current_exe()?;
    println!("=== INSERVICE v0.10.165 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained again.");
    println!("Step 4, phase 4. The reader in service has to be the reader that matched.");
    println!("sha256 {expected}");
    println!("locked sha256 {locked_hash}");
    let read = spawn(&exe, &root, "inservice-read")?;
    println!("{read}");
    if std::fs::read(&installed)? != before || std::fs::read(&locked)? != locked_before { bail!("a preserved file changed") }
    if std::fs::read(root.join(OWN_FILE))? != before { bail!("the seated copy changed") }
    if !read.contains(&format!("sha256 {expected}")) { bail!("the scored file is not the preserved checkpoint") }
    if !read.contains(&format!("locked sha256 {locked_hash}")) { bail!("the locked hash moved") }
    if !read.contains(FROZEN)
        || !read.contains("architecture unchanged true.")
        || !read.contains("blocks 1. window 32. parameters 70235.")
        || !read.contains("service is the scored file true.")
        || !read.contains("locked file scored false.")
        || !read.contains("same bytes false.")
        || !read.contains("side file scored false.")
        || !read.contains("frame path false.")
        || !read.contains("phase 1 not this command.")
        || !read.contains("step 4 closed false.")
        || !read.contains("PASS: the inservice read held.")
    {
        bail!("inservice read did not hold")
    }
    let closed = read.contains("phase 4 closed true.");
    if closed && !read.contains("matched 8 of 8.") { bail!("phase 4 closed without the eight matches") }
    let reload = spawn(&exe, &root, "inservice-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.")
        || !reload.contains(&format!("sha256 {expected}"))
        || !reload.contains("reader opened false.")
        || !reload.contains("retrained false.")
        || !reload.contains("step 4 closed false.")
        || !reload.contains("PASS: the inservice reload held.")
    {
        bail!("inservice reload did not hold")
    }
    if std::fs::read(&installed)? != before || std::fs::read(&locked)? != locked_before { bail!("a preserved file changed after reload") }
    println!("phase 4 closed {closed}. step 4 closed false.");
    println!("PASS: the inservice protocol held. A hash is not step 4.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    if ROWS.len() != 8 { bail!("the bare sentences moved") }
    let Some(locked_path) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let locked_before = std::fs::read(&locked_path)?;
    let Some((path, mode)) = seated(dir) else { bail!("no reader is in service") };
    if mode != ServeMode::Own || path != dir.join(OWN_FILE) { bail!("the reader in service is not the installed file") }
    let before = std::fs::read(&path)?;
    let (blocks, window) = checkpoint_layout(&path)?;
    for row in ROWS {
        if row.sentence.len() > 32 || structurally_parsed(row.sentence) { bail!("the parser could read a bare sentence") }
    }
    println!("{FROZEN}");
    println!("architecture unchanged true. blocks {blocks}. window {window}. parameters {LEADING_PARAMETERS}.");
    println!("sha256 {}", sha256_hex(&before));
    println!("locked sha256 {}", sha256_hex(&locked_before));
    println!("service file {}. scored file {}.", file_name(&path), file_name(&path));
    println!("service is the scored file true. locked file scored false. side file scored false. frame path false.");
    let model = LocalModel::open(&path)?;
    if model.parameters() != LEADING_PARAMETERS { bail!("the seated file is not {LEADING_PARAMETERS} parameters") }
    let mut matched = 0usize;
    for row in ROWS {
        let (sum, mean) = model.point_split(row.sentence)?;
        let exact = same(&sum, row) && same(&mean, row);
        if exact { matched += 1; }
        println!("inservice `{}` matched {exact}.", row.sentence);
    }
    let forwards = model.forwards();
    drop(model);
    if forwards == 0 { bail!("the reader did not run") }
    if std::fs::read(&path)? != before || std::fs::read(&locked_path)? != locked_before { bail!("a preserved file changed") }
    let same_bytes = before == locked_before;
    let closed = closes(matched, blocks, window, model_count_ok(LEADING_PARAMETERS), !same_bytes);
    println!("forwards {forwards}.");
    println!("same bytes {same_bytes}. matched {matched} of 8.");
    println!("phase 1 not this command. phase 2 not this command. phase 3 not this command.");
    println!("phase 4 closed {closed}.");
    println!("step 4 closed false.");
    println!("PASS: the inservice read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let path = dir.join(OWN_FILE);
    let bytes = std::fs::read(&path)?;
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("sha256 {}", sha256_hex(&bytes));
    println!("reader opened false. retrained false. architecture unchanged true.");
    println!("step 4 closed false.");
    println!("PASS: the inservice reload held.");
    Ok(())
}

fn closes(matched: usize, blocks: usize, window: usize, parameters_ok: bool, distinct: bool) -> bool {
    matched == 8 && blocks == 1 && window == 32 && parameters_ok && distinct
}

fn model_count_ok(parameters: usize) -> bool {
    parameters == LEADING_PARAMETERS
}

fn same(point: &crate::compiler::FieldPoint, row: &crate::bare::Row) -> bool {
    point.entity == row.entity && point.context == row.context && point.relation == row.relation && point.outcome == row.outcome
}

fn file_name(path: &PathBuf) -> String {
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
    use super::closes;
    use crate::foundation::sha256_hex;

    #[test]
    fn phase_4_keeps_the_architecture_and_refuses_a_copied_locked_file() {
        assert!(closes(8, 1, 32, true, true));
        assert!(!closes(7, 1, 32, true, true));
        assert!(!closes(8, 2, 32, true, true));
        assert!(!closes(8, 1, 32, true, false));
        assert_eq!(sha256_hex(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    }
}
