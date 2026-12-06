//! v0.10.105. Sentences `hold` and `stem` did not see. No rule is added. Nothing is stored.

use crate::clause::{CONTRAST, KEPT};
use crate::compiler::{train_color, LocalModel, SpanRow, LONG_PARAMETERS, OPEN_WINDOW};
use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use crate::hold::HOLD;
use crate::nerve;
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
const SIDE: &str = "maslow_v01105_side.safetensors";
const MEMORY: &str = "maslow_v01105.json";

pub(crate) struct Row {
    pub(crate) input: &'static str,
    pub(crate) fields: &'static str,
    pub(crate) second: &'static str,
    pub(crate) kind: &'static str,
    pub(crate) bucket: &'static str,
    pub(crate) forbid: &'static [&'static str],
}

pub(crate) const FRESH: &[Row] = &[
    Row { input: "birch is pink", fields: "birch||is|pink", second: "", kind: "exact", bucket: "copula", forbid: &[] },
    Row { input: "the flax looks tan by day", fields: "flax|day|is|tan", second: "", kind: "exact", bucket: "copula", forbid: &[] },
    Row { input: "loam is not white during the day", fields: "loam|day|is not|white", second: "", kind: "exact", bucket: "copula", forbid: &[] },
    Row { input: "shale is damp at dusk", fields: "shale|dusk|is|damp", second: "", kind: "exact", bucket: "copula", forbid: &[] },
    Row { input: "the moss is green", fields: "moss||is|green", second: "", kind: "exact", bucket: "copula", forbid: &[] },
    Row { input: "sedge is not blue at noon", fields: "sedge|noon|is not|blue", second: "", kind: "exact", bucket: "copula", forbid: &[] },
    Row { input: "brine looks gray under clouds", fields: "brine|clouds|is|gray", second: "", kind: "exact", bucket: "copula", forbid: &[] },
    Row { input: "kelp is dark at night", fields: "kelp|night|is|dark", second: "", kind: "exact", bucket: "copula", forbid: &[] },
    Row { input: "the day gorse is not yellow", fields: "gorse|day|is not|yellow", second: "", kind: "exact", bucket: "copula", forbid: &[] },
    Row { input: "pine is green at glen", fields: "pine|glen|is|green", second: "", kind: "exact", bucket: "copula", forbid: &[] },
    Row { input: "pinkness settles over the dusk shale", fields: "shale|dusk|is|pink", second: "", kind: "exact", bucket: "light", forbid: &[] },
    Row { input: "the moss takes on a tan tint in daylight", fields: "moss|day|is|tan", second: "", kind: "exact", bucket: "light", forbid: &[] },
    Row { input: "white sits on the flax in daylight", fields: "flax|day|is|white", second: "", kind: "exact", bucket: "light", forbid: &[] },
    Row { input: "although the day is long the birch is pink", fields: "birch||is|pink", second: "", kind: "exact", bucket: "compound", forbid: &[] },
    Row { input: "the loam is brown unless the night is long", fields: "loam||is|brown", second: "", kind: "exact", bucket: "compound", forbid: &[] },
    Row { input: "whenever the day lasts the moss is green", fields: "moss|day|is|green", second: "", kind: "exact", bucket: "compound", forbid: &[] },
    Row { input: "the shale as well as the pine is gray by day", fields: "shale|day|is|gray", second: "pine|day|is|gray", kind: "exact", bucket: "compound", forbid: &[] },
    Row { input: "before dusk the kelp turns dark", fields: "kelp|dusk|is|dark", second: "", kind: "exact", bucket: "compound", forbid: &[] },
    Row { input: "the brine is not pink so the kelp stays dark", fields: "brine||is not|pink", second: "kelp||is|dark", kind: "exact", bucket: "compound", forbid: &[] },
    Row { input: "the gorse which is yellow by day turns pink at dusk", fields: "gorse|dusk|is|pink", second: "gorse|day|is|yellow", kind: "exact", bucket: "compound", forbid: &[] },
    Row { input: "the pine is green by day but the moss is not green", fields: "pine|day|is|green", second: "moss|day|is not|green", kind: "exact", bucket: "compound", forbid: &[] },
    Row { input: "flax that covers the noon leaves the shale white", fields: "shale|flax|is|white", second: "", kind: "exact", bucket: "compound", forbid: &[] },
    Row { input: "the birch is neither pink nor tan", fields: "", second: "", kind: "reject", bucket: "reject", forbid: &["birch||is|pink", "birch||is|tan", "birch|day|is|pink", "birch|day|is|tan"] },
];

const LOSES: &[&str] = &["grass loses its blue color by day", "sky loses its gray color by day"];

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v01105_fresh");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&dir.join("examples").join("nerve"), &root.join("nerve"))?;
    let stored = root.join(checkpoint.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?);
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let exe = std::env::current_exe()?;
    println!("=== FRESH v0.10.105 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    println!("These sentences were not in the hold suite. No rule is added. Nothing is stored.");
    let read = spawn(&exe, &root, "fresh-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before { bail!("the reader checkpoint changed") }
    if !read.contains("rules added false.")
        || !read.contains("promotion gate false.")
        || !read.contains("control ledger pointer exact ")
        || !read.contains("fresh exact ")
        || !read.contains("fresh both ")
        || !read.contains("fresh reject ")
        || !read.contains("inspected exact ")
        || !read.contains("stress stored false.")
        || !read.contains("PASS: the fresh read held.")
    {
        bail!("fresh read did not hold")
    }
    let reload = spawn(&exe, &root, "fresh-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("stress stored false.") || !reload.contains("PASS: the fresh reload held.") {
        bail!("fresh reload did not hold")
    }
    println!("PASS: the fresh protocol held. A new sentence is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    check_rows()?;
    let (phase1, mut later) = probe_curriculum(dir)?;
    if phase1.len() != 24 || later.len() != 56 { bail!("the probe lesson moved") }
    for (sentence, entity, context, outcome) in CONTRAST {
        later.push(SpanRow { sentence: (*sentence).to_string(), entity: (*entity).to_string(), context: (*context).to_string(), outcome: (*outcome).to_string() });
    }
    later.push(SpanRow { sentence: "grass loses its blue color by day".into(), entity: "grass".into(), context: "day".into(), outcome: "blue".into() });
    later.push(SpanRow { sentence: "sky loses its gray color by day".into(), entity: "sky".into(), context: "day".into(), outcome: "gray".into() });
    println!("blocks 2. width 64. window {OPEN_WINDOW}.");
    println!("phase 1 rows {}. phase 2 rows {}.", phase1.len(), later.len());
    println!("phase 1 steps {PHASE1_STEPS}. phase 2 steps {PHASE2_STEPS}. phase 2 rate {PHASE2_RATE}.");
    println!("fresh rows {}.", FRESH.len());
    println!("rules added false.");
    println!("promotion gate false.");
    let side_path = dir.join(SIDE);
    let _ = std::fs::remove_file(&side_path);
    let started = Instant::now();
    let note = train_color(&path, &side_path, &phase1, &later, PHASE1_STEPS, PHASE2_STEPS, PHASE2_RATE)?;
    let train_us = started.elapsed().as_micros();
    if note.steps != 80 || note.parameters != LONG_PARAMETERS || !note.source_unchanged { bail!("the fresh train moved") }
    if std::fs::read(&path)? != before { bail!("the side file wrote the leading checkpoint") }
    let side_model = LocalModel::open_long(&side_path)?;
    let paraphrases: Vec<_> = route::cases().into_iter().filter(|case| case.kind == Kind::Paraphrase).collect();
    if paraphrases.len() != 20 { bail!("the paraphrase set moved") }
    let mut control_ledger = 0usize;
    for case in &paraphrases {
        let clauses = guard_clauses(case.input);
        let ledgers = ledgers_of(&side_model, case.input, &clauses)?;
        if ledgers.iter().any(|ledger| ledger == case.fields) { control_ledger += 1; }
    }
    let mut exact_hit = 0usize;
    let mut exact_rows = 0usize;
    let mut both_hit = 0usize;
    let mut both_rows = 0usize;
    let mut reject_hit = 0usize;
    let mut reject_rows = 0usize;
    for item in FRESH {
        let (exact, second_hit, reject, ledgers) = score_one(&side_model, item)?;
        if item.kind == "exact" {
            exact_rows += 1;
            if exact { exact_hit += 1; }
        }
        if item.kind == "reject" {
            reject_rows += 1;
            if reject { reject_hit += 1; }
        }
        if !item.second.is_empty() {
            both_rows += 1;
            if exact && second_hit { both_hit += 1; }
        }
        println!(
            "fresh `{}` bucket {} tuples {} first {} second {} gold {} exact {} both {} reject {}.",
            item.input,
            item.bucket,
            ledgers.len(),
            shown_fields(ledgers.first().map(String::as_str).unwrap_or("")),
            ledgers.get(1).map(|value| shown_fields(value)).unwrap_or_else(|| "none".into()),
            if item.fields.is_empty() { "forbid".into() } else { shown_fields(item.fields) },
            exact,
            exact && second_hit,
            reject
        );
    }
    let mut inspected = 0usize;
    let mut inspected_rows = 0usize;
    let mut kept = 0usize;
    for item in SET {
        if item.kind != "exact" { continue; }
        let clauses = guard_clauses(item.input);
        let ledgers = ledgers_of(&side_model, item.input, &clauses)?;
        let exact = ledgers.iter().any(|ledger| ledger == item.fields);
        inspected_rows += 1;
        if exact { inspected += 1; }
        if KEPT.contains(&item.input) && exact { kept += 1; }
    }
    drop(side_model);
    if std::fs::read(&path)? != before { bail!("the fresh read wrote the leading checkpoint") }
    let lesson = nerve::load_lesson(&dir.join("nerve").join("lesson.tsv"))?;
    let evidence = nerve::load_evidence(&dir.join("nerve").join("evidence"))?;
    let mut session = Session::blank();
    nerve::store_lesson(&mut session, &lesson, &evidence)?;
    if session.standing("birch", "", "is", "pink").is_some() || session.standing("moss", "", "is", "green").is_some() {
        bail!("a fresh sentence was stored")
    }
    session.save(&dir.join(MEMORY))?;
    println!("control ledger pointer exact {control_ledger} of 20.");
    println!("fresh exact {exact_hit} of {exact_rows}.");
    println!("fresh both {both_hit} of {both_rows}.");
    println!("fresh reject {reject_hit} of {reject_rows}.");
    println!("inspected exact {inspected} of {inspected_rows}.");
    println!("inspected kept {kept} of {}.", KEPT.len());
    println!("stress stored false.");
    println!("train steps {} {train_us} us. side parameters {LONG_PARAMETERS}. locked parameters {LEADING_PARAMETERS}.", note.steps);
    println!("neural proposal admitted 0. promoted false. leading bytes unchanged true.");
    println!("PASS: the fresh read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let lesson = nerve::load_lesson(&dir.join("nerve").join("lesson.tsv"))?;
    let mut session = Session::load(&dir.join(MEMORY))?;
    for row in &lesson {
        let fact = nerve::fact_of_row(&row.sentence, &row.entity, &row.context, &row.outcome);
        if !nerve::reconstructed(&mut session, &fact) { bail!("a lesson fact was not reconstructed") }
    }
    if session.standing("ann", "bay", "is", "warm") != Some("consistent") { bail!("a lesson fact did not survive") }
    if session.standing("birch", "", "is", "pink").is_some() { bail!("a fresh fact was stored") }
    println!("side promoted false. ann kept. stress stored false. forwards 0.");
    println!("parameters {LEADING_PARAMETERS}.");
    println!("PASS: the fresh reload held.");
    Ok(())
}

fn check_rows() -> Result<()> {
    if FRESH.len() != 23 || HOLD.len() != 22 || SET.len() != 30 || CONTRAST.len() != 12 { bail!("the fresh set moved") }
    let paraphrases: Vec<_> = route::cases().into_iter().filter(|case| case.kind == Kind::Paraphrase).collect();
    for row in FRESH {
        if row.input.len() > OPEN_WINDOW { bail!("a fresh sentence does not fit") }
        if SET.iter().any(|item| item.input == row.input) || HOLD.iter().any(|item| item.input == row.input) { bail!("a fresh sentence was already scored") }
        if CONTRAST.iter().any(|item| item.0 == row.input) || LOSES.contains(&row.input) { bail!("a fresh sentence is a lesson sentence") }
        if paraphrases.iter().any(|case| case.input == row.input) { bail!("a fresh sentence is a paraphrase") }
    }
    let exact = FRESH.iter().filter(|row| row.kind == "exact").count();
    let reject = FRESH.iter().filter(|row| row.kind == "reject").count();
    if exact != 22 || reject != 1 { bail!("the fresh split moved") }
    Ok(())
}

fn score_one(model: &LocalModel, item: &Row) -> Result<(bool, bool, bool, Vec<String>)> {
    let clauses = guard_clauses(item.input);
    if clauses.is_empty() { bail!("a sentence had no clause") }
    let ledgers = ledgers_of(model, item.input, &clauses)?;
    let exact = item.kind == "exact" && ledgers.iter().any(|ledger| ledger == item.fields);
    let second_hit = !item.second.is_empty() && ledgers.iter().any(|ledger| ledger == item.second);
    let reject = item.kind == "reject" && ledgers.iter().all(|ledger| !item.forbid.contains(&ledger.as_str()));
    Ok((exact, second_hit, reject, ledgers))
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
    use super::{check_rows, read, reload};
    use std::path::Path;

    #[test]
    fn the_fresh_set_was_not_in_the_hold_suite() {
        check_rows().unwrap();
    }

    #[test]
    fn the_fresh_read_does_not_write_the_locked_reader_or_store_a_sentence() {
        let root = std::env::temp_dir().join(format!("maslow_v01105_fresh_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        super::copy_tree(&crate_root.join("examples").join("nerve"), &root.join("nerve")).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(crate::compiler::write_untrained_local(&checkpoint).unwrap(), crate::foundation::LEADING_PARAMETERS);
        let before = std::fs::read(&checkpoint).unwrap();
        read(&root).unwrap();
        assert_eq!(std::fs::read(&checkpoint).unwrap(), before);
        let session = crate::foundation::Session::load(&root.join("maslow_v01105.json")).unwrap();
        assert_eq!(session.standing("ann", "bay", "is", "warm"), Some("consistent"));
        assert_eq!(session.standing("birch", "", "is", "pink"), None);
        reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
