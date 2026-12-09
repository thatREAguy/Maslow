//! v0.10.164. Step 4, phase 3. One reading the seated file matched.
//! Two documents. They are not copies, and neither is the input sentence.
//! One document is not enough. A derived sentence is not a witness.
//! Reload keeps it with the reader closed. One contradiction empties the recall.
//! `one`, `two`, `three`, and `corroborate` are not this command. Phase 4 is not this command.

use crate::bare::ROWS;
use crate::compiler::{checkpoint_layout, LocalModel};
use crate::foundation::{structurally_parsed, BoundClaim, Session, LEADING_PARAMETERS, LEADING_READER};
use crate::route::{seated, ServeMode, OWN_FILE};
use anyhow::{bail, Result};
use std::path::Path;

const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true.";
const MEMORY: &str = "maslow_v01164_retain.json";

pub fn run(dir: &Path) -> Result<()> {
    let installed = dir.join(OWN_FILE);
    if !installed.is_file() { bail!("the installed reader is not on disk") }
    let root = dir.join("maslow_v01164_retain");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let stored = root.join(OWN_FILE);
    std::fs::copy(&installed, &stored)?;
    let before = std::fs::read(&installed)?;
    let locked = crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok());
    let exe = std::env::current_exe()?;
    println!("=== RETAIN v0.10.164 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained again.");
    println!("Step 4, phase 3. Two documents. Not copies. Not the input. Phase 4 is not this command.");
    let read = spawn(&exe, &root, "retain-read")?;
    println!("{read}");
    if std::fs::read(&installed)? != before || std::fs::read(&stored)? != before { bail!("the installed file changed") }
    if locked.is_some() && crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok()) != locked { bail!("the locked checkpoint changed") }
    if !read.contains(FROZEN)
        || !read.contains("parser admitted 0.")
        || !read.contains("frame path false.")
        || !read.contains("one two three corroborate not this command.")
        || !read.contains("phase 4 not run.")
        || !read.contains("step 4 closed false.")
        || !read.contains("PASS: the retain read held.")
    {
        bail!("retain read did not hold")
    }
    let reload = spawn(&exe, &root, "retain-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.")
        || !reload.contains("reader opened false.")
        || !reload.contains("step 4 closed false.")
        || !reload.contains("PASS: the retain reload held.")
    {
        bail!("retain reload did not hold")
    }
    if std::fs::read(&installed)? != before { bail!("the installed file changed after reload") }
    let closed = read.contains("documents applied true.")
        && reload.contains("standing consistent.")
        && reload.contains("recall forwards 0.")
        && reload.contains("emptied true.")
        && reload.contains("phase 3 closed true.");
    if closed && !read.contains("one document enough false.") { bail!("phase 3 closed on one document") }
    if closed && !read.contains("copy counted false.") { bail!("phase 3 closed on a copy") }
    if closed && !read.contains("input document false.") { bail!("phase 3 used the input as a document") }
    if closed && !read.contains("derived counted false.") { bail!("phase 3 counted a derived sentence") }
    println!("phase 3 closed {closed}. step 4 closed false.");
    println!("PASS: the retain protocol held. A stored reading is not step 4.");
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
    println!("phase 3 of 4. phase 4 not run. one two three corroborate not this command.");
    println!("parser admitted 0. frame path false. derived counted false.");
    let model = LocalModel::open(&path)?;
    if model.parameters() != LEADING_PARAMETERS { bail!("the seated file is not {LEADING_PARAMETERS} parameters") }
    let mut chosen: Option<&crate::bare::Row> = None;
    for row in ROWS {
        let (sum, mean) = model.point_split(row.sentence)?;
        let exact = same(&sum, row) && same(&mean, row);
        println!("retain `{}` matched {exact}.", row.sentence);
        if exact && chosen.is_none() && color_family(row.outcome) {
            chosen = Some(row);
        }
    }
    let forwards = model.forwards();
    drop(model);
    if forwards == 0 { bail!("the reader did not run") }
    if std::fs::read(&path)? != before { bail!("the installed file changed") }
    let Some(row) = chosen else {
        println!("documents applied false. admitted 0. phase 3 closed false.");
        println!("step 4 closed false.");
        println!("PASS: the retain read held.");
        return Ok(());
    };
    let mut session = Session::blank();
    keep(&mut session, row)?;
    if session.standing(row.entity, row.context, row.relation, row.outcome) != Some("consistent") {
        bail!("two documents did not make the reading consistent");
    }
    for other in ROWS {
        if other.sentence == row.sentence { continue; }
        if session.standing(other.entity, other.context, other.relation, other.outcome).is_some() {
            bail!("a second sentence was stored");
        }
    }
    session.save(&dir.join(MEMORY))?;
    println!("chosen `{}`. admitted 1.", row.sentence);
    println!("one document enough false. copy counted false. input document false. derived counted false.");
    println!("documents applied true.");
    println!("step 4 closed false.");
    println!("PASS: the retain read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let memory = dir.join(MEMORY);
    if !memory.exists() {
        println!("admitted 0. contradiction not reached. reader opened false. phase 3 closed false.");
        println!("step 4 closed false.");
        println!("PASS: the retain reload held.");
        return Ok(());
    }
    let mut session = Session::load(&memory)?;
    let row = ROWS.iter().find(|row| session.standing(row.entity, row.context, row.relation, row.outcome) == Some("consistent")).ok_or_else(|| anyhow::anyhow!("reload found no consistent reading"))?;
    let asked = session.ask(&query(row));
    if asked.as_ref().is_some_and(|step| step.weights_loaded) { bail!("structural recall loaded weights") }
    let surface = asked.as_ref().map(|step| step.surface.as_str()).unwrap_or("");
    let decision = asked.as_ref().map(|step| step.decision).unwrap_or("none");
    let line = spoken(row);
    if decision != "reconstructed" || surface != line {
        bail!("reload did not reconstruct the reading with the reader closed");
    }
    println!("standing consistent. recall {decision}. surface {surface}. recall forwards 0.");
    oppose(&mut session, row)?;
    let after = session.standing(row.entity, row.context, row.relation, row.outcome).unwrap_or("none").to_string();
    let again = session.ask(&query(row));
    if again.as_ref().is_some_and(|step| step.weights_loaded) { bail!("a contradiction opened the reader") }
    let again_surface = again.as_ref().map(|step| step.surface.as_str()).unwrap_or("");
    if after != "contradicted" || !again_surface.is_empty() {
        bail!("one contradiction did not empty the recall");
    }
    println!("standing {after}. recall refused. surface {again_surface}. emptied true.");
    println!("reader opened false.");
    println!("phase 3 closed true.");
    println!("step 4 closed false.");
    println!("PASS: the retain reload held.");
    Ok(())
}

pub(crate) fn keep(session: &mut Session, row: &crate::bare::Row) -> Result<()> {
    let one = paper("alpha", row);
    let two = paper("beta", row);
    let derived = format!("therefore {} counts as {}\n", row.entity, row.outcome);
    if one.as_slice() == row.sentence.as_bytes() || two.as_slice() == row.sentence.as_bytes() || one == two { bail!("a document repeated the input") }
    if session.note_bound(&one, &[claim(row.entity, row.context, row.relation, row.outcome)]).is_none() { bail!("the first document did not enter") }
    if session.standing(row.entity, row.context, row.relation, row.outcome) == Some("consistent") { bail!("one document was enough") }
    if session.note_bound(&one, &[claim(row.entity, row.context, row.relation, row.outcome)]).is_some() { bail!("a copy counted") }
    if session.live_witnesses(row.entity, row.context, row.relation, row.outcome) != 1 { bail!("the copy changed the witness count") }
    if session.note_bound(derived.as_bytes(), &[]).is_some() { bail!("a derived sentence counted") }
    if session.note_bound(&two, &[claim(row.entity, row.context, row.relation, row.outcome)]).is_none() { bail!("the second document did not enter") }
    if session.live_witnesses(row.entity, row.context, row.relation, row.outcome) != 2 { bail!("two documents did not stay two witnesses") }
    Ok(())
}

pub(crate) fn oppose(session: &mut Session, row: &crate::bare::Row) -> Result<()> {
    let against = paper("gamma", row);
    let flipped = claim(row.entity, row.context, flip(row.relation), row.outcome);
    if session.note_bound(&against, &[flipped]).is_none() { bail!("the contradicting document did not enter") }
    if session.note_bound(&against, &[claim(row.entity, row.context, flip(row.relation), row.outcome)]).is_some() {
        bail!("a copy of the contradiction counted");
    }
    Ok(())
}

fn paper(label: &str, row: &crate::bare::Row) -> Vec<u8> {
    format!("{label} account\nseparate from the sentence\n{label} {} {}\n", row.entity, row.outcome).into_bytes()
}

fn claim(entity: &str, context: &str, relation: &str, outcome: &str) -> BoundClaim {
    BoundClaim { entity: entity.into(), context: context.into(), relation: relation.into(), outcome: outcome.into() }
}

pub(crate) fn query(row: &crate::bare::Row) -> String {
    if row.context.is_empty() { format!("what is {}", row.entity) } else { format!("what is {} at {}", row.entity, row.context) }
}

pub(crate) fn spoken(row: &crate::bare::Row) -> String {
    let core = if row.relation == "is" { format!("{} is {}", row.entity, row.outcome) } else { format!("{} is not {}", row.entity, row.outcome) };
    if row.context.is_empty() { core } else { format!("{core} at {}", row.context) }
}

fn same(point: &crate::compiler::FieldPoint, row: &crate::bare::Row) -> bool {
    point.entity == row.entity && point.context == row.context && point.relation == row.relation && point.outcome == row.outcome
}

fn color_family(outcome: &str) -> bool {
    matches!(outcome, "blue" | "green" | "white" | "black" | "yellow" | "gray" | "orange" | "dark")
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
    use super::{keep, oppose, query, spoken};
    use crate::bare::ROWS;
    use crate::foundation::Session;

    #[test]
    fn two_distinct_documents_keep_one_reading_and_a_contradiction_empties_it() {
        let row = &ROWS[0];
        let mut session = Session::blank();
        keep(&mut session, row).unwrap();
        assert_eq!(session.standing(row.entity, row.context, row.relation, row.outcome), Some("consistent"));
        assert_eq!(session.live_witnesses(row.entity, row.context, row.relation, row.outcome), 2);
        let asked = session.ask(&query(row)).unwrap();
        assert!(!asked.weights_loaded);
        assert_eq!(asked.decision, "reconstructed");
        assert_eq!(asked.surface, spoken(row));
        oppose(&mut session, row).unwrap();
        assert_eq!(session.standing(row.entity, row.context, row.relation, row.outcome), Some("contradicted"));
        let again = session.ask(&query(row)).unwrap();
        assert!(!again.weights_loaded);
        assert!(again.surface.is_empty());
    }
}
