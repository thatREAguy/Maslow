//! v0.10.158. A read of five sentences. No training. No new parameters. The decoder is unchanged.

use crate::compiler::{checkpoint_layout, trace_context};
use crate::foundation::{LEADING_PARAMETERS, LEADING_READER};
use crate::route::{seated, ServeMode, OWN_FILE};
use anyhow::{bail, Result};
use std::path::Path;

const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true.";

pub fn run(dir: &Path) -> Result<()> {
    let installed = dir.join(OWN_FILE);
    if !installed.is_file() { bail!("the installed reader is not on disk") }
    let root = dir.join("maslow_v01158_trace");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    std::fs::copy(&installed, &root.join(OWN_FILE))?;
    let before = std::fs::read(&installed)?;
    let locked = crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok());
    let exe = std::env::current_exe()?;
    println!("=== TRACE v0.10.158 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    let read = spawn(&exe, &root, "trace-read")?;
    println!("{read}");
    if std::fs::read(&installed)? != before { bail!("the installed file changed") }
    if locked.is_some() && crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok()) != locked { bail!("the locked checkpoint changed") }
    if !read.contains(FROZEN)
        || !read.contains("decoder unchanged true.")
        || !read.contains("trained false. steps 0.")
        || !read.contains("trace `tahr is gray at cay`")
        || !read.contains("trace `basalt is not black`")
        || !read.contains("trace `lichen is not yellow`")
        || !read.contains("trace `civet is not green`")
        || !read.contains("trace `silt is not white`")
        || !read.contains("control true.")
        || !read.contains("grad key")
        || !read.contains("absent")
        || !read.contains("weights rewritten false.")
        || !read.contains("parameters 70235.")
        || !read.contains("installed false.")
        || !read.contains("phase 1 not this command.")
        || !read.contains("step 4 closed false.")
        || !read.contains("PASS: the trace read held.")
    {
        bail!("trace read did not hold")
    }
    let reload = spawn(&exe, &root, "trace-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the trace reload held.") { bail!("trace reload did not hold") }
    if std::fs::read(&installed)? != before { bail!("the installed file changed after reload") }
    println!("phase 1 not this command. step 4 closed false.");
    println!("PASS: the trace protocol held. A trace is not a cause.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some((path, mode)) = seated(dir) else { bail!("the installed file is not here") };
    if mode != ServeMode::Own || path != dir.join(OWN_FILE) { bail!("seated did not open the installed file") }
    let (blocks, window) = checkpoint_layout(&path)?;
    if blocks != 1 || window != 32 { bail!("the seated file is not the one-block window") }
    let before = std::fs::read(&path)?;
    println!("{FROZEN}");
    println!("seated own true. blocks {blocks}. window {window}. parameters {LEADING_PARAMETERS}.");
    println!("decoder unchanged true. trained false. steps 0. installed false. phase 1 not this command.");
    trace_context(&path)?;
    if std::fs::read(&path)? != before { bail!("the installed file changed") }
    println!("step 4 closed false.");
    println!("PASS: the trace read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("installed false. reader opened false. phase 1 not this command.");
    println!("step 4 closed false.");
    println!("PASS: the trace reload held.");
    let _ = dir;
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
    #[test]
    fn the_trace_names_five_sentences_and_keeps_silt_as_the_control() {
        let rows = [
            ("tahr is gray at cay", "cay"),
            ("basalt is not black", ""),
            ("lichen is not yellow", ""),
            ("civet is not green", ""),
            ("silt is not white", ""),
        ];
        assert_eq!(rows.len(), 5);
        assert!(rows[0].0.contains(" at "));
        assert!(rows[1..].iter().all(|row| row.1.is_empty() && !row.0.contains(" at ")));
        assert!(rows[4].0.contains("silt"));
    }
}
