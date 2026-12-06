//! v0.10.100. Two clauses, and a stop on a pronoun or a light verb.
//! The thirty stress sentences are scored again. They are not stored. Nothing is promoted.

use crate::compiler::{
    clause_closed, ledger_alias, read_clauses, train_clause, Assign, LocalModel, SpanRow, LONG_PARAMETERS, OPEN_WINDOW,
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
const SIDE: &str = "maslow_v01100_side.safetensors";
const MEMORY: &str = "maslow_v01100.json";

pub(crate) const CONTRAST: &[(&str, &str, &str, &str)] = &[
    ("sky that looks blue by day", "sky", "day", "blue"),
    ("sky which is blue by day", "sky", "day", "blue"),
    ("grass that looks green during the day", "grass", "day", "green"),
    ("snow that looks white by day", "snow", "day", "white"),
    ("sun which looks yellow by day", "sun", "day", "yellow"),
    ("coal which is black at night", "coal", "night", "black"),
    ("sky that looks dark at night", "sky", "night", "dark"),
    ("sky which is gray in clouds", "sky", "clouds", "gray"),
    ("snow that is not green during the day", "snow", "day", "green"),
    ("sky which is not gray by day", "sky", "day", "gray"),
    ("grass that is not blue during the day", "grass", "day", "blue"),
    ("snow which looks white during the day", "snow", "day", "white"),
];

pub(crate) const KEPT: &[&str] = &[
    "the snow is not green at dusk though white by day",
    "quartz is blue",
    "marble looks white during the day",
    "the oak is cool at noon",
    "peat is not white during daylight",
    "the sky is blue",
    "ember is yellow at night",
    "the day sky is not blue",
    "quartz is blue at glen",
];

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v01100_clause");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&dir.join("examples").join("nerve"), &root.join("nerve"))?;
    let stored = root.join(checkpoint.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?);
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let exe = std::env::current_exe()?;
    println!("=== CLAUSE v0.10.100 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    println!("A pronoun is not an entity. A light verb is not a role. Two clauses are scored. Nothing is stored.");
    let read = spawn(&exe, &root, "clause-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before { bail!("the reader checkpoint changed") }
    if !read.contains("contrastive rows 12.")
        || !read.contains("that closed true.")
        || !read.contains("which closed true.")
        || !read.contains("under closed true.")
        || !read.contains("takes closed true.")
        || !read.contains("puts closed true.")
        || !read.contains("tuples at most 2.")
        || !read.contains("stress stored false.")
        || !read.contains("promotion gate false.")
        || !read.contains("control ledger pointer exact ")
        || !read.contains("clause exact ")
        || !read.contains("clause kept ")
        || !read.contains("clause both ")
        || !read.contains("PASS: the clause read held.")
    {
        bail!("clause read did not hold")
    }
    let reload = spawn(&exe, &root, "clause-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("stress stored false.") || !reload.contains("PASS: the clause reload held.") {
        bail!("clause reload did not hold")
    }
    println!("PASS: the clause protocol held. A second clause is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    check_contrast()?;
    let (phase1, mut later) = probe_curriculum(dir)?;
    if phase1.len() != 24 || later.len() != 56 { bail!("the probe lesson moved") }
    for (sentence, entity, context, outcome) in CONTRAST {
        if sentence.len() > OPEN_WINDOW { bail!("a contrastive sentence does not fit") }
        later.push(SpanRow { sentence: (*sentence).to_string(), entity: (*entity).to_string(), context: (*context).to_string(), outcome: (*outcome).to_string() });
    }
    println!("blocks 2. width 64. window {OPEN_WINDOW}.");
    println!("phase 1 rows {}. phase 2 rows {}.", phase1.len(), later.len());
    println!("phase 1 steps {PHASE1_STEPS}. phase 2 steps {PHASE2_STEPS}. phase 2 rate {PHASE2_RATE}.");
    println!("contrastive rows {}.", CONTRAST.len());
    println!("that closed {}.", clause_closed("that"));
    println!("which closed {}.", clause_closed("which"));
    println!("under closed {}.", clause_closed("under"));
    println!("takes closed {}.", clause_closed("takes"));
    println!("puts closed {}.", clause_closed("puts"));
    println!("quartz closed {}.", clause_closed("quartz"));
    println!("tuples at most 2.");
    println!("promotion gate false.");
    if clause_closed("quartz") || clause_closed("blue") { bail!("a content word was closed") }
    let side_path = dir.join(SIDE);
    let _ = std::fs::remove_file(&side_path);
    let started = Instant::now();
    let note = train_clause(&path, &side_path, &phase1, &later, PHASE1_STEPS, PHASE2_STEPS, PHASE2_RATE)?;
    let train_us = started.elapsed().as_micros();
    if note.steps != 80 || note.parameters != LONG_PARAMETERS || !note.source_unchanged { bail!("the clause train moved") }
    if std::fs::read(&path)? != before { bail!("the side file wrote the leading checkpoint") }
    let locked_model = LocalModel::open(&path)?;
    let side_model = LocalModel::open_long(&side_path)?;
    let paraphrases: Vec<_> = route::cases().into_iter().filter(|case| case.kind == Kind::Paraphrase).collect();
    if paraphrases.len() != 20 { bail!("the paraphrase set moved") }
    let mut control_ledger = 0usize;
    for case in &paraphrases {
        let clauses = read_clauses(case.input);
        if clauses.len() > 2 { bail!("a paraphrase split into more than two clauses") }
        let ledgers = ledgers_of(&side_model, &clauses)?;
        if ledgers.iter().any(|ledger| ledger == case.fields) { control_ledger += 1; }
    }
    let mut exact_hit = 0usize;
    let mut exact_rows = 0usize;
    let mut kept_hit = 0usize;
    let mut both_hit = 0usize;
    let mut both_rows = 0usize;
    let mut widest = 1usize;
    for item in SET {
        let clauses = read_clauses(item.input);
        if clauses.is_empty() || clauses.len() > 2 { bail!("a stress sentence split past two clauses") }
        widest = widest.max(clauses.len());
        let ledgers = ledgers_of(&side_model, &clauses)?;
        let exact = item.kind == "exact" && ledgers.iter().any(|ledger| ledger == item.fields);
        let second_hit = !item.second.is_empty() && ledgers.iter().any(|ledger| ledger == item.second);
        let reject = item.kind == "reject" && ledgers.iter().all(|ledger| !item.forbid.contains(&ledger.as_str()));
        if item.kind == "exact" {
            exact_rows += 1;
            if exact { exact_hit += 1; }
        }
        if KEPT.contains(&item.input) && exact { kept_hit += 1; }
        if !item.second.is_empty() {
            both_rows += 1;
            if exact && second_hit { both_hit += 1; }
        }
        let first = ledgers.first().map(String::as_str).unwrap_or("");
        let second = ledgers.get(1).map(String::as_str).unwrap_or("");
        println!(
            "clause `{}` tuples {} first {} second {} gold {} exact {} both {} reject {}.",
            item.input,
            ledgers.len(),
            shown_fields(first),
            if second.is_empty() { "none".to_string() } else { shown_fields(second) },
            if item.fields.is_empty() { "forbid".to_string() } else { shown_fields(item.fields) },
            exact,
            exact && second_hit,
            reject
        );
    }
    drop(side_model);
    drop(locked_model);
    if std::fs::read(&path)? != before { bail!("the clause read wrote the leading checkpoint") }
    let lesson = nerve::load_lesson(&dir.join("nerve").join("lesson.tsv"))?;
    let evidence = nerve::load_evidence(&dir.join("nerve").join("evidence"))?;
    let mut session = Session::blank();
    nerve::store_lesson(&mut session, &lesson, &evidence)?;
    if session.standing("sky", "day", "is", "blue").is_some() || session.standing("quartz", "", "is", "blue").is_some() {
        bail!("a stress sentence was stored")
    }
    session.save(&dir.join(MEMORY))?;
    println!("control ledger pointer exact {control_ledger} of 20.");
    println!("clause exact {exact_hit} of {exact_rows}.");
    println!("clause kept {kept_hit} of {}.", KEPT.len());
    println!("clause both {both_hit} of {both_rows}.");
    println!("widest split {widest}.");
    println!("stress stored false.");
    println!("train steps {} {train_us} us. side parameters {LONG_PARAMETERS}. locked parameters {LEADING_PARAMETERS}.", note.steps);
    println!("neural proposal admitted 0. promoted false. leading bytes unchanged true.");
    println!("PASS: the clause read held.");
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
    if session.standing("sky", "day", "is", "blue").is_some() || session.standing("quartz", "glen", "is", "blue").is_some() {
        bail!("a stress fact was stored")
    }
    println!("side promoted false. ann kept. stress stored false. forwards 0.");
    println!("parameters {LEADING_PARAMETERS}.");
    println!("PASS: the clause reload held.");
    Ok(())
}

fn check_contrast() -> Result<()> {
    if CONTRAST.len() != 12 || KEPT.len() != 9 || SET.len() != 30 { bail!("the clause set moved") }
    for (sentence, _, _, _) in CONTRAST {
        if SET.iter().any(|item| item.input == *sentence) { bail!("a contrastive sentence is a stress sentence") }
        if !sentence.split_whitespace().any(|word| word == "that" || word == "which") { bail!("a contrastive sentence lost the pronoun") }
    }
    let quartz = read_clauses("quartz is blue");
    let split = read_clauses("the sky is blue by day but the grass is not blue");
    let relative = read_clauses("snow that looks white during the day stays cold");
    if quartz != ["quartz is blue"] || split.len() != 2 || relative.len() != 2 { bail!("a clause split moved") }
    if !relative[0].starts_with("snow looks white") { bail!("the relative clause lost its head") }
    Ok(())
}

fn ledgers_of(model: &LocalModel, clauses: &[String]) -> Result<Vec<String>> {
    let mut ledgers = Vec::new();
    for clause in clauses {
        let read = model.point_assign_clause(clause, Assign::Greedy)?;
        let ledger = format!("{}|{}|{}|{}", ledger_alias(&read.entity), ledger_alias(&read.context), read.relation, ledger_alias(&read.outcome));
        if !ledgers.contains(&ledger) {
            ledgers.push(ledger);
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
    use super::{check_contrast, read, reload};
    use std::path::Path;

    #[test]
    fn the_clause_split_keeps_a_simple_copula() {
        check_contrast().unwrap();
    }

    #[test]
    fn the_clause_read_does_not_write_the_locked_reader_or_store_a_sentence() {
        let root = std::env::temp_dir().join(format!("maslow_v01100_clause_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        super::copy_tree(&crate_root.join("examples").join("nerve"), &root.join("nerve")).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(crate::compiler::write_untrained_local(&checkpoint).unwrap(), crate::foundation::LEADING_PARAMETERS);
        let before = std::fs::read(&checkpoint).unwrap();
        read(&root).unwrap();
        assert_eq!(std::fs::read(&checkpoint).unwrap(), before);
        let session = crate::foundation::Session::load(&root.join("maslow_v01100.json")).unwrap();
        assert_eq!(session.standing("ann", "bay", "is", "warm"), Some("consistent"));
        assert_eq!(session.standing("quartz", "", "is", "blue"), None);
        assert_eq!(session.standing("sky", "day", "is", "blue"), None);
        reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
