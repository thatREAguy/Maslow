//! v0.10.103. Sentences this series did not inspect. No new rule. Nothing is stored.

use crate::clause::{CONTRAST, KEPT};
use crate::compiler::{
    bind_main_context, lemma_alias, read_clauses, train_color, Assign, LocalModel, SpanRow, LONG_PARAMETERS, OPEN_WINDOW,
};
use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use crate::nerve;
use crate::probe::probe_curriculum;
use crate::route::{self, Kind};
use crate::stress::SET;
use anyhow::{bail, Result};
use std::path::Path;
use std::time::Instant;

const PHASE1_STEPS: u32 = 40;
const PHASE2_STEPS: u32 = 40;
const PHASE2_RATE: f64 = 0.3;
const SIDE: &str = "maslow_v01103_side.safetensors";
const MEMORY: &str = "maslow_v01103.json";

pub(crate) struct Row {
    pub(crate) input: &'static str,
    pub(crate) fields: &'static str,
    pub(crate) second: &'static str,
    pub(crate) kind: &'static str,
    pub(crate) bucket: &'static str,
    pub(crate) forbid: &'static [&'static str],
}

pub(crate) const HOLD: &[Row] = &[
    Row { input: "flint is red", fields: "flint||is|red", second: "", kind: "exact", bucket: "copula", forbid: &[] },
    Row { input: "the cedar looks brown by day", fields: "cedar|day|is|brown", second: "", kind: "exact", bucket: "copula", forbid: &[] },
    Row { input: "wool is not black during the day", fields: "wool|day|is not|black", second: "", kind: "exact", bucket: "copula", forbid: &[] },
    Row { input: "the reed is pale at dawn", fields: "reed|dawn|is|pale", second: "", kind: "exact", bucket: "copula", forbid: &[] },
    Row { input: "slate looks gray under clouds", fields: "slate|clouds|is|gray", second: "", kind: "exact", bucket: "copula", forbid: &[] },
    Row { input: "the pond is blue", fields: "pond||is|blue", second: "", kind: "exact", bucket: "copula", forbid: &[] },
    Row { input: "bark is not white at frost", fields: "bark|frost|is not|white", second: "", kind: "exact", bucket: "copula", forbid: &[] },
    Row { input: "clay looks yellow by day", fields: "clay|day|is|yellow", second: "", kind: "exact", bucket: "copula", forbid: &[] },
    Row { input: "flint is red at glen", fields: "flint|glen|is|red", second: "", kind: "exact", bucket: "copula", forbid: &[] },
    Row { input: "the day pond is not blue", fields: "pond|day|is not|blue", second: "", kind: "exact", bucket: "copula", forbid: &[] },
    Row { input: "the pond takes on a red tint in daylight", fields: "pond|day|is|red", second: "", kind: "exact", bucket: "light", forbid: &[] },
    Row { input: "white sits on the wool in daylight", fields: "wool|day|is|white", second: "", kind: "exact", bucket: "light", forbid: &[] },
    Row { input: "redness settles over the night pond", fields: "pond|night|is|red", second: "", kind: "exact", bucket: "light", forbid: &[] },
    Row { input: "brownish is how the clay looks by day", fields: "clay|day|is|brown", second: "", kind: "exact", bucket: "light", forbid: &[] },
    Row { input: "after dawn the pond turns dark", fields: "pond|dawn|is|dark", second: "", kind: "exact", bucket: "compound", forbid: &[] },
    Row { input: "the reed is green by day but the pond is not green", fields: "reed|day|is|green", second: "pond|day|is not|green", kind: "exact", bucket: "compound", forbid: &[] },
    Row { input: "mist that covers the noon leaves the pond gray", fields: "pond|mist|is|gray", second: "", kind: "exact", bucket: "compound", forbid: &[] },
    Row { input: "the cedar which is green by day turns brown at dusk", fields: "cedar|dusk|is|brown", second: "cedar|day|is|green", kind: "exact", bucket: "compound", forbid: &[] },
    Row { input: "the clay is brown because the day is long", fields: "clay||is|brown", second: "", kind: "exact", bucket: "compound", forbid: &[] },
    Row { input: "both the reed and the pond are green by day", fields: "reed|day|is|green", second: "pond|day|is|green", kind: "exact", bucket: "compound", forbid: &[] },
    Row { input: "the wool which looks white at frost stays damp", fields: "wool|frost|is|white", second: "", kind: "exact", bucket: "compound", forbid: &[] },
    Row { input: "the pond is neither red nor brown", fields: "", second: "", kind: "reject", bucket: "reject", forbid: &["pond||is|red", "pond||is|brown", "pond|day|is|red", "pond|day|is|brown"] },
];

const LOSES: &[&str] = &[
    "grass loses its blue color by day",
    "sky loses its gray color by day",
];

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v01103_hold");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&dir.join("examples").join("nerve"), &root.join("nerve"))?;
    let stored = root.join(checkpoint.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?);
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let exe = std::env::current_exe()?;
    println!("=== HOLD v0.10.103 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    println!("These sentences were not in the stress suite. No rule is added. Nothing is stored.");
    let read = spawn(&exe, &root, "hold-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before { bail!("the reader checkpoint changed") }
    if !read.contains("rules added false.")
        || !read.contains("promotion gate false.")
        || !read.contains("control ledger pointer exact ")
        || !read.contains("hold exact ")
        || !read.contains("hold both ")
        || !read.contains("hold reject ")
        || !read.contains("inspected exact ")
        || !read.contains("stress stored false.")
        || !read.contains("PASS: the hold read held.")
    {
        bail!("hold read did not hold")
    }
    let reload = spawn(&exe, &root, "hold-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("stress stored false.") || !reload.contains("PASS: the hold reload held.") {
        bail!("hold reload did not hold")
    }
    println!("PASS: the hold protocol held. A new sentence is not a promotion.");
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
    println!("hold rows {}.", HOLD.len());
    println!("rules added false.");
    println!("promotion gate false.");
    let side_path = dir.join(SIDE);
    let _ = std::fs::remove_file(&side_path);
    let started = Instant::now();
    let note = train_color(&path, &side_path, &phase1, &later, PHASE1_STEPS, PHASE2_STEPS, PHASE2_RATE)?;
    let train_us = started.elapsed().as_micros();
    if note.steps != 80 || note.parameters != LONG_PARAMETERS || !note.source_unchanged { bail!("the hold train moved") }
    if std::fs::read(&path)? != before { bail!("the side file wrote the leading checkpoint") }
    let side_model = LocalModel::open_long(&side_path)?;
    let paraphrases: Vec<_> = route::cases().into_iter().filter(|case| case.kind == Kind::Paraphrase).collect();
    if paraphrases.len() != 20 { bail!("the paraphrase set moved") }
    let mut control_ledger = 0usize;
    for case in &paraphrases {
        let clauses = read_clauses(case.input);
        let ledgers = ledgers_of(&side_model, case.input, &clauses)?;
        if ledgers.iter().any(|ledger| ledger == case.fields) { control_ledger += 1; }
    }
    let mut exact_hit = 0usize;
    let mut exact_rows = 0usize;
    let mut both_hit = 0usize;
    let mut both_rows = 0usize;
    let mut reject_hit = 0usize;
    let mut reject_rows = 0usize;
    for item in HOLD {
        let (exact, second_hit, reject, ledgers) = score_one(&side_model, item.input, item.fields, item.second, item.kind, item.forbid)?;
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
            "hold `{}` bucket {} tuples {} first {} second {} gold {} exact {} both {} reject {}.",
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
        let (exact, _, _, _) = score_one(&side_model, item.input, item.fields, item.second, item.kind, item.forbid)?;
        inspected_rows += 1;
        if exact { inspected += 1; }
        if KEPT.contains(&item.input) && exact { kept += 1; }
    }
    drop(side_model);
    if std::fs::read(&path)? != before { bail!("the hold read wrote the leading checkpoint") }
    let lesson = nerve::load_lesson(&dir.join("nerve").join("lesson.tsv"))?;
    let evidence = nerve::load_evidence(&dir.join("nerve").join("evidence"))?;
    let mut session = Session::blank();
    nerve::store_lesson(&mut session, &lesson, &evidence)?;
    if session.standing("flint", "", "is", "red").is_some() || session.standing("pond", "", "is", "blue").is_some() {
        bail!("a hold sentence was stored")
    }
    session.save(&dir.join(MEMORY))?;
    println!("control ledger pointer exact {control_ledger} of 20.");
    println!("hold exact {exact_hit} of {exact_rows}.");
    println!("hold both {both_hit} of {both_rows}.");
    println!("hold reject {reject_hit} of {reject_rows}.");
    println!("inspected exact {inspected} of {inspected_rows}.");
    println!("inspected kept {kept} of {}.", KEPT.len());
    println!("stress stored false.");
    println!("train steps {} {train_us} us. side parameters {LONG_PARAMETERS}. locked parameters {LEADING_PARAMETERS}.", note.steps);
    println!("neural proposal admitted 0. promoted false. leading bytes unchanged true.");
    println!("PASS: the hold read held.");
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
    if session.standing("flint", "", "is", "red").is_some() || session.standing("pond", "dawn", "is", "dark").is_some() {
        bail!("a hold fact was stored")
    }
    println!("side promoted false. ann kept. stress stored false. forwards 0.");
    println!("parameters {LEADING_PARAMETERS}.");
    println!("PASS: the hold reload held.");
    Ok(())
}

fn check_rows() -> Result<()> {
    if HOLD.len() != 22 || SET.len() != 30 || CONTRAST.len() != 12 { bail!("the hold set moved") }
    let paraphrases: Vec<_> = route::cases().into_iter().filter(|case| case.kind == Kind::Paraphrase).collect();
    for row in HOLD {
        if row.input.len() > OPEN_WINDOW { bail!("a hold sentence does not fit") }
        if SET.iter().any(|item| item.input == row.input) { bail!("a hold sentence is a stress sentence") }
        if CONTRAST.iter().any(|item| item.0 == row.input) || LOSES.contains(&row.input) { bail!("a hold sentence is a lesson sentence") }
        if paraphrases.iter().any(|case| case.input == row.input) { bail!("a hold sentence is a paraphrase") }
    }
    let exact = HOLD.iter().filter(|row| row.kind == "exact").count();
    let reject = HOLD.iter().filter(|row| row.kind == "reject").count();
    if exact != 21 || reject != 1 { bail!("the hold split moved") }
    Ok(())
}

fn score_one(model: &LocalModel, input: &str, fields: &str, second: &str, kind: &str, forbid: &[&str]) -> Result<(bool, bool, bool, Vec<String>)> {
    let clauses = read_clauses(input);
    if clauses.is_empty() || clauses.len() > 2 { bail!("a sentence split past two clauses") }
    let ledgers = ledgers_of(model, input, &clauses)?;
    let exact = kind == "exact" && ledgers.iter().any(|ledger| ledger == fields);
    let second_hit = !second.is_empty() && ledgers.iter().any(|ledger| ledger == second);
    let reject = kind == "reject" && ledgers.iter().all(|ledger| !forbid.contains(&ledger.as_str()));
    Ok((exact, second_hit, reject, ledgers))
}

fn ledgers_of(model: &LocalModel, sentence: &str, clauses: &[String]) -> Result<Vec<String>> {
    let mut ledgers = Vec::new();
    for clause in clauses {
        let read = model.point_assign_color(clause, Assign::Greedy)?;
        let ledger = format!("{}|{}|{}|{}", lemma_alias(&read.entity), lemma_alias(&read.context), read.relation, lemma_alias(&read.outcome));
        if !ledgers.contains(&ledger) {
            ledgers.push(ledger);
        }
    }
    let coordinated = sentence.contains(" and ") || sentence.contains(" but ");
    if clauses.len() == 1 && !ledgers.is_empty() {
        ledgers[0] = bind_main_context(sentence, &ledgers[0]);
    }
    if coordinated && ledgers.len() == 2 {
        let first: Vec<&str> = ledgers[0].split('|').collect();
        let second: Vec<&str> = ledgers[1].split('|').collect();
        if first.len() == 4 && second.len() == 4 && second[1].is_empty() && matches!(first[1], "day" | "night") {
            let inherited = format!("{}|{}|{}|{}", second[0], first[1], second[2], second[3]);
            if inherited != ledgers[0] && !ledgers.contains(&inherited) {
                ledgers[1] = inherited;
            }
        }
    }
    Ok(ledgers)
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
    fn the_hold_set_was_not_in_the_stress_suite() {
        check_rows().unwrap();
    }

    #[test]
    fn the_hold_read_does_not_write_the_locked_reader_or_store_a_sentence() {
        let root = std::env::temp_dir().join(format!("maslow_v01103_hold_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        super::copy_tree(&crate_root.join("examples").join("nerve"), &root.join("nerve")).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(crate::compiler::write_untrained_local(&checkpoint).unwrap(), crate::foundation::LEADING_PARAMETERS);
        let before = std::fs::read(&checkpoint).unwrap();
        read(&root).unwrap();
        assert_eq!(std::fs::read(&checkpoint).unwrap(), before);
        let session = crate::foundation::Session::load(&root.join("maslow_v01103.json")).unwrap();
        assert_eq!(session.standing("ann", "bay", "is", "warm"), Some("consistent"));
        assert_eq!(session.standing("flint", "", "is", "red"), None);
        assert_eq!(session.standing("pond", "", "is", "blue"), None);
        reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
