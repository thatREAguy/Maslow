//! v0.10.98. Thirty sentences the probe frames were not written for.
//! The lesson is the probe lesson. No frame is added. Nothing is stored. Nothing is promoted.

use crate::compiler::{
    adjunct_object, copula_frame, first_prep_object, ledger_alias, makes_frame, prenominal_pair, train_probe, Assign, LocalModel, LONG_PARAMETERS, OPEN_WINDOW,
};
use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use crate::nerve;
use crate::probe::probe_curriculum;
use crate::route::{self, Kind};
use anyhow::{bail, Result};
use std::path::Path;
use std::time::Instant;

const PHASE1_STEPS: u32 = 40;
const PHASE2_STEPS: u32 = 40;
const PHASE2_RATE: f64 = 0.3;
const SIDE: &str = "maslow_v0198_side.safetensors";
const MEMORY: &str = "maslow_v0198.json";

pub(crate) struct Item {
    pub(crate) input: &'static str,
    pub(crate) fields: &'static str,
    pub(crate) second: &'static str,
    pub(crate) kind: &'static str,
    pub(crate) forbid: &'static [&'static str],
}

pub(crate) const SET: &[Item] = &[
    Item { input: "the sky takes on a blue tint in daylight", fields: "sky|day|is|blue", second: "", kind: "exact", forbid: &[] },
    Item { input: "snow loses its green color during the day", fields: "snow|day|is not|green", second: "", kind: "exact", forbid: &[] },
    Item { input: "darkness settles over the night sky", fields: "sky|night|is|dark", second: "", kind: "exact", forbid: &[] },
    Item { input: "the sun puts on a yellow cast by day", fields: "sun|day|is|yellow", second: "", kind: "exact", forbid: &[] },
    Item { input: "grass holds a green look through the day", fields: "grass|day|is|green", second: "", kind: "exact", forbid: &[] },
    Item { input: "coal wears a black shade at night", fields: "coal|night|is|black", second: "", kind: "exact", forbid: &[] },
    Item { input: "clouds lend the sky a gray cast", fields: "sky|clouds|is|gray", second: "", kind: "exact", forbid: &[] },
    Item { input: "the night brings dark to the sky", fields: "sky|night|is|dark", second: "", kind: "exact", forbid: &[] },
    Item { input: "white sits on the snow in daylight", fields: "snow|day|is|white", second: "", kind: "exact", forbid: &[] },
    Item { input: "heat keeps the sun yellow by day", fields: "sun|day|is|yellow", second: "", kind: "exact", forbid: &[] },
    Item { input: "the sky which is blue by day turns dark at night", fields: "sky|night|is|dark", second: "sky|day|is|blue", kind: "exact", forbid: &[] },
    Item { input: "snow that looks white during the day stays cold", fields: "snow|day|is|white", second: "", kind: "exact", forbid: &[] },
    Item { input: "the grass that looks green in daylight hides the soil", fields: "grass|day|is|green", second: "", kind: "exact", forbid: &[] },
    Item { input: "a sky that appears dark at night hides the sun", fields: "sky|night|is|dark", second: "", kind: "exact", forbid: &[] },
    Item { input: "coal which is black at night sits beside the snow", fields: "coal|night|is|black", second: "", kind: "exact", forbid: &[] },
    Item { input: "the sun which looks yellow by day warms the grass", fields: "sun|day|is|yellow", second: "", kind: "exact", forbid: &[] },
    Item { input: "clouds that cover the day leave the sky gray", fields: "sky|clouds|is|gray", second: "", kind: "exact", forbid: &[] },
    Item { input: "the snow is not green at dusk though white by day", fields: "snow|day|is not|green", second: "snow|day|is|white", kind: "exact", forbid: &[] },
    Item { input: "while the day lasts the grass is green and the sky is blue", fields: "grass|day|is|green", second: "sky|day|is|blue", kind: "exact", forbid: &[] },
    Item { input: "the sky is blue by day but the grass is not blue", fields: "sky|day|is|blue", second: "grass|day|is not|blue", kind: "exact", forbid: &[] },
    Item { input: "quartz is blue", fields: "quartz||is|blue", second: "", kind: "exact", forbid: &[] },
    Item { input: "the day sky is neither gray nor green", fields: "", second: "", kind: "reject", forbid: &["sky|day|is|gray", "sky|day|is|green"] },
    Item { input: "marble looks white during the day", fields: "marble|day|is|white", second: "", kind: "exact", forbid: &[] },
    Item { input: "the oak is cool at noon", fields: "oak|noon|is|cool", second: "", kind: "exact", forbid: &[] },
    Item { input: "peat is not white during daylight", fields: "peat|day|is not|white", second: "", kind: "exact", forbid: &[] },
    Item { input: "the sky is blue", fields: "sky||is|blue", second: "", kind: "exact", forbid: &[] },
    Item { input: "linen looks gray under clouds", fields: "linen|clouds|is|gray", second: "", kind: "exact", forbid: &[] },
    Item { input: "ember is yellow at night", fields: "ember|night|is|yellow", second: "", kind: "exact", forbid: &[] },
    Item { input: "the day sky is not blue", fields: "sky|day|is not|blue", second: "", kind: "exact", forbid: &[] },
    Item { input: "quartz is blue at glen", fields: "quartz|glen|is|blue", second: "", kind: "exact", forbid: &[] },
];

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v0198_stress");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&dir.join("examples").join("nerve"), &root.join("nerve"))?;
    let stored = root.join(checkpoint.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?);
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let exe = std::env::current_exe()?;
    println!("=== STRESS v0.10.98 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    println!("Thirty sentences are not in the lesson. No frame is added. A promotion gate is not this command.");
    let read = spawn(&exe, &root, "stress-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before { bail!("the reader checkpoint changed") }
    if !read.contains("stress rows 30.")
        || !read.contains("new frame false.")
        || !read.contains("promotion gate false.")
        || !read.contains("stress stored false.")
        || !read.contains("control ledger pointer exact ")
        || !read.contains("stress exact ")
        || !read.contains("stress lock exact ")
        || !read.contains("stress open exact ")
        || !read.contains("stress reject held ")
        || !read.contains("PASS: the stress read held.")
    {
        bail!("stress read did not hold")
    }
    let reload = spawn(&exe, &root, "stress-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.")
        || !reload.contains("stress stored false.")
        || !reload.contains("PASS: the stress reload held.")
    {
        bail!("stress reload did not hold")
    }
    println!("PASS: the stress protocol held. A new sentence is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    check_set()?;
    let paraphrases: Vec<_> = route::cases().into_iter().filter(|case| case.kind == Kind::Paraphrase).collect();
    if paraphrases.len() != 20 { bail!("the paraphrase set moved") }
    let (phase1, later) = probe_curriculum(dir)?;
    let lesson_sentences: Vec<String> = phase1.iter().chain(later.iter()).map(|row| row.sentence.clone()).collect();
    for item in SET {
        if paraphrases.iter().any(|case| case.input == item.input) || lesson_sentences.iter().any(|sentence| sentence == item.input) {
            bail!("a stress sentence was already a lesson");
        }
    }
    println!("blocks 2. width 64. window {OPEN_WINDOW}.");
    println!("stress rows {}.", SET.len());
    println!("new frame false.");
    println!("promotion gate false.");
    println!("phase 1 rows {}. phase 2 rows {}.", phase1.len(), later.len());
    println!("phase 1 steps {PHASE1_STEPS}. phase 2 steps {PHASE2_STEPS}. phase 2 rate {PHASE2_RATE}.");
    let side_path = dir.join(SIDE);
    let _ = std::fs::remove_file(&side_path);
    let started = Instant::now();
    let note = train_probe(&path, &side_path, &phase1, &later, PHASE1_STEPS, PHASE2_STEPS, PHASE2_RATE)?;
    let train_us = started.elapsed().as_micros();
    if note.steps != 80 || note.parameters != LONG_PARAMETERS || !note.source_unchanged { bail!("the stress train moved") }
    if std::fs::read(&path)? != before { bail!("the side file wrote the leading checkpoint") }
    let locked_model = LocalModel::open(&path)?;
    let side_model = LocalModel::open_long(&side_path)?;
    if locked_model.parameters() != LEADING_PARAMETERS || side_model.parameters() != LONG_PARAMETERS { bail!("a reader size moved") }
    let mut control_locked = 0usize;
    let mut control_ledger = 0usize;
    for case in &paraphrases {
        let locked_point = locked_model.point_assign(case.input, true, Assign::Greedy)?;
        let side_point = side_model.point_assign_probe(case.input, Assign::Greedy)?;
        let locked_fields = format!("{}|{}|{}|{}", locked_point.entity, locked_point.context, locked_point.relation, locked_point.outcome);
        let ledger = ledger_of(&side_point.entity, &side_point.context, &side_point.relation, &side_point.outcome);
        if locked_fields == case.fields { control_locked += 1; }
        if ledger == case.fields { control_ledger += 1; }
    }
    let mut exact_hit = 0usize;
    let mut exact_rows = 0usize;
    let mut lock_hit = 0usize;
    let mut lock_rows = 0usize;
    let mut open_hit = 0usize;
    let mut open_rows = 0usize;
    let mut reject_hit = 0usize;
    let mut reject_rows = 0usize;
    for item in SET {
        let side_point = side_model.point_assign_probe(item.input, Assign::Greedy)?;
        let ledger = ledger_of(&side_point.entity, &side_point.context, &side_point.relation, &side_point.outcome);
        let bias = bias_name(item.input);
        let locked_bias = bias == "makes" || bias == "copula" || bias == "prenominal";
        let exact = item.kind == "exact" && ledger == item.fields;
        let reject = item.kind == "reject" && !item.forbid.contains(&ledger.as_str());
        if item.kind == "exact" {
            exact_rows += 1;
            if exact { exact_hit += 1; }
            if locked_bias {
                lock_rows += 1;
                if exact { lock_hit += 1; }
            } else {
                open_rows += 1;
                if exact { open_hit += 1; }
            }
        }
        if item.kind == "reject" {
            reject_rows += 1;
            if reject { reject_hit += 1; }
        }
        println!(
            "stress `{}` bias {bias} pointer {} gold {} exact {} reject {} second {}.",
            item.input,
            shown_fields(&ledger),
            if item.fields.is_empty() { "forbid".to_string() } else { shown_fields(item.fields) },
            exact,
            reject,
            if item.second.is_empty() { "none".to_string() } else { shown_fields(item.second) }
        );
    }
    drop(side_model);
    drop(locked_model);
    if std::fs::read(&path)? != before { bail!("the stress read wrote the leading checkpoint") }
    let lesson = nerve::load_lesson(&dir.join("nerve").join("lesson.tsv"))?;
    let evidence = nerve::load_evidence(&dir.join("nerve").join("evidence"))?;
    let mut session = Session::blank();
    nerve::store_lesson(&mut session, &lesson, &evidence)?;
    for item in SET {
        let parts: Vec<&str> = item.fields.split('|').collect();
        if parts.len() == 4 && session.standing(parts[0], parts[1], parts[2], parts[3]).is_some() {
            bail!("a stress sentence was stored");
        }
    }
    if session.standing("quartz", "", "is", "blue").is_some() || session.standing("marble", "day", "is", "white").is_some() {
        bail!("an unseen entity was stored")
    }
    session.save(&dir.join(MEMORY))?;
    println!("control locked pointer exact {control_locked} of 20. control ledger pointer exact {control_ledger} of 20.");
    println!("stress exact {exact_hit} of {exact_rows}.");
    println!("stress lock exact {lock_hit} of {lock_rows}.");
    println!("stress open exact {open_hit} of {open_rows}.");
    println!("stress reject held {reject_hit} of {reject_rows}.");
    println!("one pointer was scored. a second fact was not a match.");
    println!("stress stored false.");
    println!("train steps {} {train_us} us. side parameters {}. locked parameters {LEADING_PARAMETERS}.", note.steps, note.parameters);
    println!("neural proposal admitted 0. promoted false. leading bytes unchanged true.");
    println!("PASS: the stress read held.");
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
    println!("PASS: the stress reload held.");
    Ok(())
}

fn check_set() -> Result<()> {
    if SET.len() != 30 { bail!("the stress set moved") }
    let mut seen = std::collections::BTreeSet::new();
    let mut exact = 0usize;
    let mut reject = 0usize;
    let mut second = 0usize;
    let mut open = 0usize;
    for item in SET {
        if !seen.insert(item.input) { bail!("a stress sentence was repeated") }
        if item.input.len() > OPEN_WINDOW { bail!("a stress sentence is over the window") }
        if item.kind == "exact" {
            exact += 1;
            if item.fields.split('|').count() != 4 { bail!("an exact row lost its fields") }
        } else if item.kind == "reject" {
            reject += 1;
            if item.forbid.is_empty() { bail!("a reject row had nothing to forbid") }
        } else {
            bail!("an unknown stress kind")
        }
        if !item.second.is_empty() { second += 1; }
        let bias = bias_name(item.input);
        if bias != "makes" && bias != "copula" && bias != "prenominal" { open += 1; }
    }
    if exact != 29 || reject != 1 || second < 4 || open < 8 { bail!("the stress split moved") }
    if makes_frame("night makes the sky dark").is_none() || copula_frame("is cool at glen oak").is_none() {
        bail!("a probe frame moved")
    }
    Ok(())
}

fn bias_name(sentence: &str) -> &'static str {
    if makes_frame(sentence).is_some() {
        "makes"
    } else if copula_frame(sentence).is_some() {
        "copula"
    } else if prenominal_pair(sentence).is_some() {
        "prenominal"
    } else if first_prep_object(sentence).is_some() {
        "prep"
    } else if adjunct_object(sentence).is_some() {
        "adjunct"
    } else {
        "bare"
    }
}

fn ledger_of(entity: &str, context: &str, relation: &str, outcome: &str) -> String {
    format!("{}|{}|{}|{}", ledger_alias(entity), ledger_alias(context), relation, ledger_alias(outcome))
}

fn shown(value: &str) -> &str {
    if value.is_empty() { "abstain" } else { value }
}

fn shown_fields(value: &str) -> String {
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
    use super::{check_set, read, reload};
    use std::path::Path;

    #[test]
    fn the_stress_set_is_outside_the_lesson() {
        check_set().unwrap();
    }

    #[test]
    fn the_stress_read_does_not_write_the_locked_reader_or_store_a_sentence() {
        let root = std::env::temp_dir().join(format!("maslow_v0198_stress_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        super::copy_tree(&crate_root.join("examples").join("nerve"), &root.join("nerve")).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(crate::compiler::write_untrained_local(&checkpoint).unwrap(), crate::foundation::LEADING_PARAMETERS);
        let before = std::fs::read(&checkpoint).unwrap();
        read(&root).unwrap();
        assert_eq!(std::fs::read(&checkpoint).unwrap(), before);
        let session = crate::foundation::Session::load(&root.join("maslow_v0198.json")).unwrap();
        assert_eq!(session.standing("ann", "bay", "is", "warm"), Some("consistent"));
        assert_eq!(session.standing("quartz", "", "is", "blue"), None);
        assert_eq!(session.standing("marble", "day", "is", "white"), None);
        assert_eq!(session.standing("sky", "day", "is", "blue"), None);
        reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
