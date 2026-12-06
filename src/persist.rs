//! v0.10.113. Phase 2 of 3. One emitted proposal. Two documents that are not copies.
//! One witness is not enough. A copy is not a witness. A later contradiction blocks the fact.
//! The other gain rows are not admitted.

use crate::clause::CONTRAST;
use crate::compiler::{train_color, LocalModel, SpanRow, LONG_PARAMETERS};
use crate::fit::fit_ledger;
use crate::foundation::{BoundClaim, Session, LEADING_PARAMETERS, LEADING_READER};
use crate::gain::GAIN;
use crate::probe::probe_curriculum;
use crate::stem::{guard_clauses, ledgers_of};
use anyhow::{bail, Result};
use std::path::Path;

const PHASE1_STEPS: u32 = 40;
const PHASE2_STEPS: u32 = 40;
const PHASE2_RATE: f64 = 0.3;
const SIDE: &str = "maslow_v01113_side.safetensors";
const MEMORY: &str = "maslow_v01113.json";
const ONE: &[u8] = b"witness one\nchert is gray\n";
const TWO: &[u8] = b"witness two\nchert is gray\n";
const AGAINST: &[u8] = b"witness three\nchert is not gray\n";

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v01113_persist");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&dir.join("examples").join("nerve"), &root.join("nerve"))?;
    let stored = root.join(checkpoint.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?);
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let locked_before = std::fs::read(&checkpoint)?;
    let exe = std::env::current_exe()?;
    println!("=== PERSIST v0.10.113 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    println!("This is phase 2. A matched row is not admitted. Phase 3 is not this command.");
    let read = spawn(&exe, &root, "persist-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before || std::fs::read(&checkpoint)? != locked_before { bail!("the reader checkpoint changed") }
    if !read.contains("phase 2 of 3.")
        || !read.contains("proposal emitted ")
        || !read.contains("one witness enough false.")
        || !read.contains("copy counted false.")
        || !read.contains("standing consistent.")
        || !read.contains("other rows admitted 0.")
        || !read.contains("PASS: the persist read held.")
    {
        bail!("persist read did not hold")
    }
    let reload = spawn(&exe, &root, "persist-reload")?;
    println!("{reload}");
    if !reload.contains("standing consistent.") || !reload.contains("contradiction blocked true.") || !reload.contains("PASS: the persist reload held.") {
        bail!("persist reload did not hold")
    }
    println!("PASS: the persist protocol held. A stored fact is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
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
    if note.steps != 80 || note.parameters != LONG_PARAMETERS || !note.source_unchanged { bail!("the persist train moved") }
    if std::fs::read(&path)? != before { bail!("the side file wrote the leading checkpoint") }
    let side = LocalModel::open_long(&side_path)?;
    let ledgers = route_ledgers(&side, "chert is gray")?;
    drop(side);
    let emitted = ledgers.iter().any(|ledger| ledger == "chert||is|gray");
    println!("phase 2 of 3. phase 3 not run.");
    println!("proposal emitted {emitted}.");
    if !emitted { bail!("the route file did not emit the proposal") }
    let mut session = Session::blank();
    if session.note_bound(ONE, &[gray()]).is_none() { bail!("the first document did not enter") }
    if session.standing("chert", "", "is", "gray") == Some("consistent") { bail!("one witness was enough") }
    println!("one witness enough false.");
    if session.note_bound(ONE, &[gray()]).is_some() { bail!("a copy counted") }
    if session.standing("chert", "", "is", "gray") == Some("consistent") { bail!("a copy made the fact consistent") }
    println!("copy counted false.");
    if session.note_bound(TWO, &[gray()]).is_none() { bail!("the second document did not enter") }
    if session.standing("chert", "", "is", "gray") != Some("consistent") { bail!("two documents did not make the fact consistent") }
    println!("standing consistent.");
    let others = others_admitted(&session);
    if others != 0 { bail!("a matched row was admitted") }
    println!("other rows admitted {others}.");
    session.save(&dir.join(MEMORY))?;
    let loaded = Session::load(&dir.join(MEMORY))?;
    if loaded.standing("chert", "", "is", "gray") != Some("consistent") { bail!("reload did not keep the fact") }
    if std::fs::read(&path)? != before { bail!("the persist read wrote the leading checkpoint") }
    println!("neural proposal admitted 0. promoted false. leading bytes unchanged true.");
    println!("PASS: the persist read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let mut session = Session::load(&dir.join(MEMORY))?;
    if session.standing("chert", "", "is", "gray") != Some("consistent") { bail!("the stored fact did not survive") }
    if others_admitted(&session) != 0 { bail!("a matched row survived") }
    println!("standing consistent.");
    if session.note_bound(AGAINST, &[BoundClaim { entity: "chert".into(), context: String::new(), relation: "is not".into(), outcome: "gray".into() }]).is_none() {
        bail!("the contradicting document did not enter");
    }
    let blocked = session.standing("chert", "", "is", "gray") != Some("consistent");
    if !blocked { bail!("one contradiction did not block the fact") }
    println!("contradiction blocked true.");
    println!("parameters {LEADING_PARAMETERS}.");
    println!("PASS: the persist reload held.");
    Ok(())
}

fn gray() -> BoundClaim {
    BoundClaim { entity: "chert".into(), context: String::new(), relation: "is".into(), outcome: "gray".into() }
}

fn others_admitted(session: &Session) -> usize {
    GAIN.iter()
        .filter(|row| row.kind == "exact" && row.fields != "chert||is|gray")
        .filter(|row| {
            let mut parts = row.fields.split('|');
            let entity = parts.next().unwrap_or("");
            let context = parts.next().unwrap_or("");
            let relation = parts.next().unwrap_or("");
            let outcome = parts.next().unwrap_or("");
            session.standing(entity, context, relation, outcome).is_some()
        })
        .count()
}

fn route_ledgers(model: &LocalModel, sentence: &str) -> Result<Vec<String>> {
    let clauses = guard_clauses(sentence);
    let ledgers = ledgers_of(model, sentence, &clauses)?;
    Ok(ledgers.into_iter().map(|ledger| fit_ledger(sentence, &ledger)).collect())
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
    use super::{gray, others_admitted, AGAINST, ONE, TWO};
    use crate::foundation::{BoundClaim, Session};
    use crate::compiler::write_untrained_local;
    use crate::foundation::LEADING_PARAMETERS;
    use std::path::Path;

    #[test]
    fn one_witness_is_not_enough_and_a_contradiction_blocks() {
        let mut session = Session::blank();
        assert!(session.note_bound(ONE, &[gray()]).is_some());
        assert_ne!(session.standing("chert", "", "is", "gray"), Some("consistent"));
        assert!(session.note_bound(ONE, &[gray()]).is_none());
        assert_ne!(session.standing("chert", "", "is", "gray"), Some("consistent"));
        assert!(session.note_bound(TWO, &[gray()]).is_some());
        assert_eq!(session.standing("chert", "", "is", "gray"), Some("consistent"));
        assert_eq!(others_admitted(&session), 0);
        assert!(session.note_bound(AGAINST, &[BoundClaim { entity: "chert".into(), context: String::new(), relation: "is not".into(), outcome: "gray".into() }]).is_some());
        assert_ne!(session.standing("chert", "", "is", "gray"), Some("consistent"));
    }

    #[test]
    fn the_persist_read_does_not_write_the_locked_reader() {
        let root = std::env::temp_dir().join(format!("maslow_v01113_persist_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        super::copy_tree(&crate_root.join("examples").join("nerve"), &root.join("nerve")).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(write_untrained_local(&checkpoint).unwrap(), LEADING_PARAMETERS);
        let before = std::fs::read(&checkpoint).unwrap();
        super::read(&root).unwrap();
        assert_eq!(std::fs::read(&checkpoint).unwrap(), before);
        super::reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
