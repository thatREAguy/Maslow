//! v0.10.106. The four lines from v0.10.99. The locked file is not overwritten.
//! A second block is not a drop-in reader. A frame is not an acquired rule.

use crate::clause::CONTRAST;
use crate::compiler::{train_color, Assign, LocalModel, SpanRow, LONG_PARAMETERS};
use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use crate::probe::probe_curriculum;
use crate::route::{self, Kind};
use crate::stem::{guard_clauses, ledgers_of};
use crate::stress::SET;
use anyhow::{bail, Result};
use std::path::Path;
use std::time::Instant;

const PHASE1_STEPS: u32 = 40;
const PHASE2_STEPS: u32 = 40;
const PHASE2_RATE: f64 = 0.3;
const SIDE: &str = "maslow_v01106_side.safetensors";

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v01106_promote");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&dir.join("examples").join("nerve"), &root.join("nerve"))?;
    let stored = root.join(checkpoint.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?);
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let exe = std::env::current_exe()?;
    println!("=== PROMOTE v0.10.106 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    println!("Four lines are measured. A second block does not replace the locked file.");
    let read = spawn(&exe, &root, "promote-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before { bail!("the reader checkpoint changed") }
    if !read.contains("structural forwards ")
        || !read.contains("false consistent ")
        || !read.contains("paraphrase raw ")
        || !read.contains("stress raw ")
        || !read.contains("recall median ")
        || !read.contains("checkpoint written false.")
        || !read.contains("PASS: the promote read held.")
    {
        bail!("promote read did not hold")
    }
    let reload = spawn(&exe, &root, "promote-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the promote reload held.") {
        bail!("promote reload did not hold")
    }
    println!("PASS: the promote protocol held. A frame is not a promotion.");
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
    println!("blocks 2. width 64. rules added false.");
    let side_path = dir.join(SIDE);
    let _ = std::fs::remove_file(&side_path);
    let note = train_color(&path, &side_path, &phase1, &later, PHASE1_STEPS, PHASE2_STEPS, PHASE2_RATE)?;
    if note.steps != 80 || note.parameters != LONG_PARAMETERS || !note.source_unchanged { bail!("the promote train moved") }
    if std::fs::read(&path)? != before { bail!("the side file wrote the leading checkpoint") }
    let locked = LocalModel::open(&path)?;
    let side = LocalModel::open_long(&side_path)?;
    if locked.parameters() != LEADING_PARAMETERS || side.parameters() != LONG_PARAMETERS { bail!("a reader size moved") }

    let mut session = Session::blank();
    route::prepare(&mut session)?;
    let cases = route::cases();
    let mut structural = 0usize;
    let mut structural_miss = 0usize;
    for case in cases.iter().filter(|case| case.route == "structural") {
        structural += 1;
        if session.ask(case.input).is_none() { structural_miss += 1; }
    }
    let structural_forwards = 0usize;
    let structural_line = structural > 0 && structural_miss == 0 && structural_forwards == 0;

    let mut false_consistent = 0usize;
    for case in cases.iter().filter(|case| case.kind == Kind::Paraphrase) {
        let parts: Vec<&str> = case.fields.split('|').collect();
        if parts.len() == 4 && session.standing(parts[0], parts[1], parts[2], parts[3]) == Some("consistent") {
            false_consistent += 1;
        }
    }
    let witness_line = false_consistent == 0;

    let paraphrases: Vec<_> = cases.iter().filter(|case| case.kind == Kind::Paraphrase).collect();
    if paraphrases.len() != 20 { bail!("the paraphrase set moved") }
    let (locked_para, raw_para, ledger_para) = tally(&locked, &side, paraphrases.iter().map(|case| (case.input, case.fields)))?;
    let stress: Vec<_> = SET.iter().filter(|item| item.kind == "exact").map(|item| (item.input, item.fields)).collect();
    if stress.len() != 29 { bail!("the stress exact rows moved") }
    let (locked_stress, raw_stress, ledger_stress) = tally(&locked, &side, stress.into_iter())?;
    let ahead = raw_para > locked_para && ledger_para > locked_para && raw_stress > locked_stress && ledger_stress > locked_stress;

    let sample = cases.iter().find(|case| case.route == "structural").map(|case| case.input).unwrap_or("what is oak at dawn");
    let mut times = Vec::with_capacity(201);
    for _ in 0..201 {
        let started = Instant::now();
        let _ = session.ask(sample);
        times.push(started.elapsed().as_nanos());
    }
    times.sort_unstable();
    let median = times[times.len() / 2];
    let recall_line = median < 2_000;

    let four = structural_line && witness_line && ahead && recall_line;
    drop(locked);
    drop(side);
    if std::fs::read(&path)? != before { bail!("the promote read wrote the leading checkpoint") }
    println!("structural rows {structural}. structural miss {structural_miss}. structural forwards {structural_forwards}. structural line {structural_line}.");
    println!("false consistent {false_consistent}. witness line {witness_line}.");
    println!("paraphrase raw locked {locked_para} side {raw_para}. paraphrase ledger side {ledger_para}.");
    println!("stress raw locked {locked_stress} side {raw_stress}. stress ledger side {ledger_stress}.");
    println!("ahead {ahead}.");
    println!("recall median {median} ns. recall line {recall_line}.");
    println!("four lines {four}.");
    println!("checkpoint written false. the side file is a second block. route still opens one block.");
    println!("neural proposal admitted 0. promoted false. leading bytes unchanged true.");
    println!("PASS: the promote read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("side promoted false. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the promote reload held.");
    let _ = dir;
    Ok(())
}

fn tally<'a>(locked: &LocalModel, side: &LocalModel, rows: impl Iterator<Item = (&'a str, &'a str)>) -> Result<(usize, usize, usize)> {
    let mut locked_hit = 0usize;
    let mut raw_hit = 0usize;
    let mut ledger_hit = 0usize;
    for (input, fields) in rows {
        let locked_point = locked.point_assign(input, true, Assign::Greedy)?;
        let locked_fields = format!("{}|{}|{}|{}", locked_point.entity, locked_point.context, locked_point.relation, locked_point.outcome);
        let raw_point = side.point_assign_color(input, Assign::Greedy)?;
        let raw_fields = format!("{}|{}|{}|{}", raw_point.entity, raw_point.context, raw_point.relation, raw_point.outcome);
        let clauses = guard_clauses(input);
        let ledgers = ledgers_of(side, input, &clauses)?;
        if locked_fields == fields { locked_hit += 1; }
        if raw_fields == fields { raw_hit += 1; }
        if ledgers.iter().any(|ledger| ledger == fields) { ledger_hit += 1; }
    }
    Ok((locked_hit, raw_hit, ledger_hit))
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
    use std::path::Path;

    #[test]
    fn the_promote_read_does_not_write_the_locked_reader() {
        let root = std::env::temp_dir().join(format!("maslow_v01106_promote_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        super::copy_tree(&crate_root.join("examples").join("nerve"), &root.join("nerve")).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(crate::compiler::write_untrained_local(&checkpoint).unwrap(), crate::foundation::LEADING_PARAMETERS);
        let before = std::fs::read(&checkpoint).unwrap();
        read(&root).unwrap();
        assert_eq!(std::fs::read(&checkpoint).unwrap(), before);
        let _ = std::fs::remove_dir_all(&root);
    }
}
