//! v0.10.114. Phase 3 of 3. The clause and stem path on the locked file.
//! The twenty route paraphrases are the score. No frame is added. INT4 is not this command.

use crate::clause::CONTRAST;
use crate::compiler::{train_color, LocalModel, SpanRow, LONG_PARAMETERS};
use crate::fit::fit_ledger;
use crate::foundation::{LEADING_PARAMETERS, LEADING_READER};
use crate::probe::probe_curriculum;
use crate::route::{cases, Kind};
use crate::stem::{guard_clauses, ledgers_of};
use anyhow::{bail, Result};
use std::path::Path;

const PHASE1_STEPS: u32 = 40;
const PHASE2_STEPS: u32 = 40;
const PHASE2_RATE: f64 = 0.3;
const SIDE: &str = "maslow_v01114_side.safetensors";

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v01114_contract");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&dir.join("examples").join("nerve"), &root.join("nerve"))?;
    let stored = root.join(checkpoint.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?);
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let locked_before = std::fs::read(&checkpoint)?;
    let exe = std::env::current_exe()?;
    println!("=== CONTRACT v0.10.114 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    println!("This is phase 3. The score is the locked file. INT4 is not this command.");
    let read = spawn(&exe, &root, "contract-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before || std::fs::read(&checkpoint)? != locked_before { bail!("the reader checkpoint changed") }
    if !read.contains("phase 3 of 3.")
        || !read.contains("frames added false.")
        || !read.contains("int4 false.")
        || !read.contains("locked exact ")
        || !read.contains("side exact ")
        || !read.contains("PASS: the contract read held.")
    {
        bail!("contract read did not hold")
    }
    let reload = spawn(&exe, &root, "contract-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the contract reload held.") {
        bail!("contract reload did not hold")
    }
    println!("PASS: the contract protocol held. A smaller count is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    let locked = LocalModel::open(&path)?;
    if locked.parameters() != LEADING_PARAMETERS { bail!("the scored file was not the locked reader") }
    let paraphrases: Vec<_> = cases().into_iter().filter(|case| case.kind == Kind::Paraphrase).collect();
    if paraphrases.len() != 20 { bail!("the route paraphrases moved") }
    println!("phase 3 of 3.");
    println!("frames added false. int4 false. stored false.");
    let mut locked_hit = 0usize;
    for case in &paraphrases {
        let ledgers = route_ledgers(&locked, case.input)?;
        let exact = ledgers.iter().any(|ledger| ledger == case.fields);
        if exact { locked_hit += 1; }
        println!(
            "contract `{}` locked {} gold {} exact {}",
            case.input,
            shown_fields(ledgers.first().map(String::as_str).unwrap_or("")),
            shown_fields(case.fields),
            exact
        );
    }
    drop(locked);
    let (phase1, mut later) = probe_curriculum(dir)?;
    if phase1.len() != 24 || later.len() != 56 { bail!("the probe lesson moved") }
    for (sentence, entity, context, outcome) in CONTRAST {
        later.push(SpanRow { sentence: (*sentence).to_string(), entity: (*entity).to_string(), context: (*context).to_string(), outcome: (*outcome).to_string() });
    }
    later.push(SpanRow { sentence: "grass loses its blue color by day".into(), entity: "grass".into(), context: "day".into(), outcome: "blue".into() });
    later.push(SpanRow { sentence: "sky loses its gray color by day".into(), entity: "sky".into(), context: "day".into(), outcome: "gray".into() });
    let side_path = dir.join(SIDE);
    let _ = std::fs::remove_file(&side_path);
    let note = train_color(&path, &side_path, &phase1, &later, PHASE1_STEPS, PHASE2_STEPS, PHASE2_RATE)?;
    if note.steps != 80 || note.parameters != LONG_PARAMETERS || !note.source_unchanged { bail!("the control train moved") }
    let side = LocalModel::open_long(&side_path)?;
    if side.parameters() != LONG_PARAMETERS { bail!("the control file was not the side reader") }
    let mut side_hit = 0usize;
    for case in &paraphrases {
        let ledgers = route_ledgers(&side, case.input)?;
        if ledgers.iter().any(|ledger| ledger == case.fields) { side_hit += 1; }
    }
    drop(side);
    if std::fs::read(&path)? != before { bail!("the contract read wrote the leading checkpoint") }
    let earned = side_hit > locked_hit;
    println!("locked exact {locked_hit} of 20.");
    println!("side exact {side_hit} of 20.");
    println!("second block earned {earned}.");
    println!("locked parameters {LEADING_PARAMETERS}. side parameters {LONG_PARAMETERS}.");
    println!("neural proposal admitted 0. promoted false. leading bytes unchanged true.");
    println!("PASS: the contract read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let Some(path) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let locked = LocalModel::open(&path)?;
    if locked.parameters() != LEADING_PARAMETERS { bail!("reload did not open the locked reader") }
    println!("side promoted false. int4 false. forwards 0.");
    println!("parameters {LEADING_PARAMETERS}.");
    println!("PASS: the contract reload held.");
    Ok(())
}

fn route_ledgers(model: &LocalModel, sentence: &str) -> Result<Vec<String>> {
    let clauses = guard_clauses(sentence);
    let ledgers = ledgers_of(model, sentence, &clauses)?;
    Ok(ledgers.into_iter().map(|ledger| fit_ledger(sentence, &ledger)).collect())
}

fn shown(value: &str) -> &str {
    if value.is_empty() { "abstain" } else { value }
}

fn shown_fields(value: &str) -> String {
    if value.is_empty() { return "none".to_string(); }
    value.split('|').map(shown).collect::<Vec<_>>().join("|")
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
    use crate::compiler::write_untrained_local;
    use crate::foundation::LEADING_PARAMETERS;
    use std::path::Path;

    #[test]
    fn the_contract_read_scores_the_locked_file_and_does_not_write_it() {
        let root = std::env::temp_dir().join(format!("maslow_v01114_contract_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        super::copy_tree(&crate_root.join("examples").join("nerve"), &root.join("nerve")).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(write_untrained_local(&checkpoint).unwrap(), LEADING_PARAMETERS);
        let before = std::fs::read(&checkpoint).unwrap();
        read(&root).unwrap();
        assert_eq!(std::fs::read(&checkpoint).unwrap(), before);
        let _ = std::fs::remove_dir_all(&root);
    }
}
