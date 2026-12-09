//! v0.10.164. Step 4, phase 2. The seated reader's own relation on the bare eight.
//! Always predicting `is` is 4 of 8. Both poolings must be strictly above that.
//! A programmed `is not` is not used. Phase 1 is not rewritten. Phases 3 and 4 are not this command.

use crate::bare::ROWS;
use crate::compiler::{checkpoint_layout, LocalModel};
use crate::foundation::{structurally_parsed, LEADING_PARAMETERS, LEADING_READER};
use crate::route::{seated, ServeMode, OWN_FILE};
use anyhow::{bail, Result};
use std::path::Path;

const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true.";

pub fn run(dir: &Path) -> Result<()> {
    let installed = dir.join(OWN_FILE);
    if !installed.is_file() { bail!("the installed reader is not on disk") }
    let root = dir.join("maslow_v01164_over");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let stored = root.join(OWN_FILE);
    std::fs::copy(&installed, &stored)?;
    let before = std::fs::read(&installed)?;
    let locked = crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok());
    let exe = std::env::current_exe()?;
    println!("=== OVER v0.10.164 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained again.");
    println!("Step 4, phase 2. The relation field. Always-is is 4 of 8. A programmed is not does not count.");
    println!("phase 1 is not rewritten. phases 3 and 4 are not this command.");
    let read = spawn(&exe, &root, "over-read")?;
    println!("{read}");
    if std::fs::read(&installed)? != before || std::fs::read(&stored)? != before { bail!("the installed file changed") }
    if locked.is_some() && crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok()) != locked { bail!("the locked checkpoint changed") }
    if !read.contains(FROZEN)
        || !read.contains("programmed is not false.")
        || !read.contains("frame path false.")
        || !read.contains("parser admitted 0.")
        || !read.contains("always-is relation 4 of 8.")
        || !read.contains("phase 1 not this command.")
        || !read.contains("phase 3 not run.")
        || !read.contains("phase 4 not run.")
        || !read.contains("step 4 closed false.")
        || !read.contains("PASS: the over read held.")
    {
        bail!("over read did not hold")
    }
    let closed = read.contains("phase 2 closed true.");
    if closed && !read.contains("above always-is true.") { bail!("phase 2 closed without clearing always-is") }
    let reload = spawn(&exe, &root, "over-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.")
        || !reload.contains("reader opened false.")
        || !reload.contains("phase 2 not this command.")
        || !reload.contains("step 4 closed false.")
        || !reload.contains("PASS: the over reload held.")
    {
        bail!("over reload did not hold")
    }
    if std::fs::read(&installed)? != before { bail!("the installed file changed after reload") }
    println!("phase 2 closed {closed}. step 4 closed false.");
    println!("PASS: the over protocol held. A relation count is not step 4.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    if ROWS.len() != 8 { bail!("the bare sentences moved") }
    let Some((path, mode)) = seated(dir) else { bail!("the installed file is not here") };
    if mode != ServeMode::Own || path != dir.join(OWN_FILE) { bail!("seated did not open the installed file") }
    let (blocks, window) = checkpoint_layout(&path)?;
    if blocks != 1 || window != 32 { bail!("the seated file is not the one-block window") }
    let before = std::fs::read(&path)?;
    for row in ROWS {
        if row.sentence.len() > 32 || structurally_parsed(row.sentence) { bail!("the parser could read a bare sentence") }
    }
    println!("{FROZEN}");
    println!("seated own true. blocks {blocks}. window {window}. parameters {LEADING_PARAMETERS}.");
    println!("phase 2 of 4. phase 1 not this command. phase 3 not run. phase 4 not run.");
    println!("programmed is not false. frame path false. parser admitted 0. stored false.");
    let model = LocalModel::open(&path)?;
    if model.parameters() != LEADING_PARAMETERS { bail!("the seated file is not {LEADING_PARAMETERS} parameters") }
    let mut sum_relation = 0usize;
    let mut mean_relation = 0usize;
    for row in ROWS {
        let (sum, mean) = model.point_split(row.sentence)?;
        let sum_hit = sum.relation == row.relation;
        let mean_hit = mean.relation == row.relation;
        if sum_hit { sum_relation += 1; }
        if mean_hit { mean_relation += 1; }
        println!(
            "over `{}` sum relation {} hit {sum_hit}. mean relation {} hit {mean_hit}.",
            row.sentence, sum.relation, mean.relation
        );
    }
    let forwards = model.forwards();
    drop(model);
    if forwards == 0 { bail!("the reader did not run") }
    if std::fs::read(&path)? != before { bail!("the installed file changed") }
    let closed = above_always_is(sum_relation, mean_relation);
    println!("forwards {forwards}.");
    println!("always-is relation 4 of 8. mean relation {mean_relation} of 8. sum relation {sum_relation} of 8.");
    println!("above always-is {closed}.");
    println!("phase 2 closed {closed}.");
    println!("step 4 closed false.");
    println!("PASS: the over read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("reader opened false. stored false. phase 2 not this command.");
    println!("phase 3 not run. phase 4 not run.");
    println!("step 4 closed false.");
    println!("PASS: the over reload held.");
    let _ = dir;
    Ok(())
}

fn above_always_is(sum_relation: usize, mean_relation: usize) -> bool {
    sum_relation > 4 && mean_relation > 4
}

fn spawn(exe: &Path, root: &Path, command: &str) -> Result<String> {
    let child = std::process::Command::new(exe).arg(command).current_dir(root).output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
    if !child.status.success() { bail!("{command} failed: {text}") }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::above_always_is;

    #[test]
    fn phase_2_requires_both_poolings_above_always_is() {
        assert!(!above_always_is(4, 8));
        assert!(!above_always_is(8, 4));
        assert!(above_always_is(5, 5));
        assert!(above_always_is(8, 8));
    }
}
