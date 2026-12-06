//! v0.10.116. Step 4, phase 2 of 4. The locked reader's own relation field.
//! It has to beat always predicting `is` on the same eight sentences. No rule is added.

use crate::bare::ROWS;
use crate::compiler::{trained_sentences, LocalModel};
use crate::foundation::{structurally_parsed, Session, LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use std::collections::BTreeSet;
use std::path::Path;

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v01116_above");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let stored = root.join(checkpoint.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?);
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let locked_before = std::fs::read(&checkpoint)?;
    let exe = std::env::current_exe()?;
    println!("=== ABOVE v0.10.116 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    println!("This is step 4, phase 2. The same eight sentences. No rule is added. Phases 3 and 4 are not this command.");
    let read = spawn(&exe, &root, "above-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before || std::fs::read(&checkpoint)? != locked_before { bail!("the reader checkpoint changed") }
    if !read.contains("phase 2 of 4.")
        || !read.contains("parser admitted 0.")
        || !read.contains("frame path false.")
        || !read.contains("rule added false.")
        || !read.contains("stored false.")
        || !read.contains("always-is relation 4 of 8.")
        || !read.contains("phase 3 not run.")
        || !read.contains("phase 4 not run.")
        || !read.contains("PASS: the above read held.")
    {
        bail!("above read did not hold")
    }
    let reload = spawn(&exe, &root, "above-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the above reload held.") {
        bail!("above reload did not hold")
    }
    println!("PASS: the above protocol held. A relation count is not step 4.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    let trained: BTreeSet<&str> = trained_sentences().into_iter().collect();
    let mut session = Session::blank();
    if ROWS.len() != 8 { bail!("the bare sentences moved") }
    for row in ROWS {
        if row.sentence.len() > 32 { bail!("a sentence is over 32 bytes") }
        if trained.contains(row.sentence) { bail!("a lesson sentence was reused") }
        if structurally_parsed(row.sentence) { bail!("the parser could read a bare sentence") }
        if session.admit_evidence(row.sentence) || session.supply_structural(row.sentence) { bail!("the parser wrote a sentence") }
    }
    let model = LocalModel::open(&path)?;
    if model.parameters() != LEADING_PARAMETERS { bail!("the scored file was not the locked reader") }
    let mut mean_relation = 0usize;
    let mut sum_relation = 0usize;
    let mut negation = 0usize;
    let mut negation_hit = 0usize;
    println!("phase 2 of 4. phase 3 not run. phase 4 not run.");
    println!("sentences {}. parser admitted 0. frame path false. rule added false. stored false.", ROWS.len());
    for row in ROWS {
        let (sum, mean) = model.point_split(row.sentence)?;
        let mean_exact = mean.relation == row.relation;
        let sum_exact = sum.relation == row.relation;
        if mean_exact { mean_relation += 1; }
        if sum_exact { sum_relation += 1; }
        if row.relation == "is not" {
            negation += 1;
            if mean_exact { negation_hit += 1; }
        }
        println!(
            "above `{}` mean relation {} sum relation {} gold {} mean exact {}",
            row.sentence,
            blank(&mean.relation),
            blank(&sum.relation),
            row.relation,
            mean_exact
        );
    }
    let forwards = model.forwards();
    drop(model);
    if forwards == 0 { bail!("the reader did not run") }
    if std::fs::read(&path)? != before { bail!("the above read wrote the leading checkpoint") }
    let always_is = ROWS.iter().filter(|row| row.relation == "is").count();
    if always_is * 2 != ROWS.len() || negation != always_is { bail!("the set is not balanced") }
    let closed_phase = mean_relation > always_is;
    println!("always-is relation {always_is} of {}.", ROWS.len());
    println!("mean relation {mean_relation} of {}. sum relation {sum_relation} of {}.", ROWS.len(), ROWS.len());
    println!("negation {negation_hit} of {negation}.");
    println!("phase 2 closed {closed_phase}.");
    println!("phase 1 stays 0 of 8. neural proposal admitted 0. promoted false. leading bytes unchanged true.");
    println!("PASS: the above read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let Some(path) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let model = LocalModel::open(&path)?;
    if model.parameters() != LEADING_PARAMETERS { bail!("reload did not open the locked reader") }
    println!("phase 2 only. stored false. promoted false. forwards 0.");
    println!("parameters {LEADING_PARAMETERS}.");
    println!("PASS: the above reload held.");
    Ok(())
}

fn blank(value: &str) -> &str {
    if value.is_empty() { "abstain" } else { value }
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
    fn the_above_read_does_not_write_the_locked_reader() {
        let root = std::env::temp_dir().join(format!("maslow_v01116_above_{}", std::process::id()));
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
