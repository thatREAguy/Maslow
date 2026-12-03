//! v0.10.29 field scoring.
//! The reader stays at 70,235 parameters. Admission uses a fixed confidence threshold.
//! It does not see the expected answer. Every predicted field is printed.

use crate::acquire::find_checkpoint;
use crate::compiler::{LocalModel, LocalReading};
use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use crate::gate::MaslowGate;
use crate::route::{self, Kind};
use anyhow::Result;
use std::path::Path;

const LEDGER: &str = "maslow_v0129_ledger.json";
const KEPT: &str = "maslow_v0129_kept.txt";
const SEED: u64 = 91028;
const ADMIT_AT: f32 = 0.90;
const CONTENT: &[&str] = &[
    "sky", "grass", "snow", "coal", "sun", "oak", "kettle", "lamp", "bell", "river", "day", "night", "clouds", "sunset", "dawn", "frost", "market", "storm", "blue", "green", "white", "black", "yellow", "gray", "orange", "dark", "hot", "cold", "open", "shut", "holds", "blocks", "follows",
];

struct Reader {
    path: std::path::PathBuf,
    gate: MaslowGate,
    loads: usize,
    unloads: usize,
    forwards: u64,
    parameters: usize,
}

impl Reader {
    fn new(path: std::path::PathBuf) -> Self {
        Self { path, gate: MaslowGate::new(200_000), loads: 0, unloads: 0, forwards: 0, parameters: 0 }
    }

    fn read_one(&mut self, sentence: &str) -> Result<LocalReading> {
        self.gate.authorize_local_reader()?;
        self.gate.begin_reader(&self.path, LEADING_PARAMETERS)?;
        self.loads += 1;
        let model = LocalModel::open(&self.path)?;
        self.gate.charge_reader_forward()?;
        self.gate.charge_reader_forward()?;
        let reading = model.read(sentence)?;
        self.parameters = reading.parameters;
        self.forwards = self.forwards.saturating_add(reading.forwards);
        drop(model);
        self.gate.release_language();
        self.unloads += 1;
        if self.gate.active_language_parameters() != 0 {
            anyhow::bail!("the reader stayed loaded");
        }
        Ok(reading)
    }
}

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = find_checkpoint(dir) else {
        anyhow::bail!("no local checkpoint");
    };
    let root = dir.join("maslow_v0129_fieldscore");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let stored = root.join(checkpoint.file_name().unwrap());
    std::fs::copy(&checkpoint, &stored)?;
    let exe = std::env::current_exe()?;
    println!("=== FIELDSCORE v0.10.29 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. Admit at {ADMIT_AT:.2} without the answer key. Seed {SEED}.");
    let read = spawn(&exe, &root, "fieldscore-read")?;
    println!("{read}");
    if !read.contains("PASS: the fieldscore read held.") {
        anyhow::bail!("fieldscore read did not hold");
    }
    std::fs::remove_file(&stored)?;
    if find_checkpoint(&root).is_some() {
        anyhow::bail!("the checkpoint was still present at restart");
    }
    let reload = spawn(&exe, &root, "fieldscore-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the fieldscore reload held.") {
        anyhow::bail!("fieldscore reload opened the reader");
    }
    println!("PASS: the fieldscore protocol held. A confidence is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = find_checkpoint(dir) else {
        anyhow::bail!("no local checkpoint");
    };
    let order = shuffled();
    let mut session = Session::blank();
    route::prepare(&mut session)?;
    let mut reader = Reader::new(path);
    let mut structural = 0usize;
    let mut refused = 0usize;
    let mut missing = 0usize;
    let mut skipped = 0usize;
    let mut withheld = 0usize;
    let mut entity = 0usize;
    let mut context = 0usize;
    let mut relation = 0usize;
    let mut outcome = 0usize;
    let mut exact = 0usize;
    let mut false_admits = 0usize;
    let mut kept = Vec::new();
    let mut structural_while_loaded = 0usize;
    println!("order seed {SEED}. first neural {} last structural {}.", first_neural(&order), last_structural(&order));
    for case in &order {
        if let Some(found) = session.ask(case.input) {
            if reader.gate.active_language_parameters() != 0 {
                structural_while_loaded += 1;
            }
            if case.route != "structural" || found.decision != case.decision || found.surface != case.surface || found.conflict != case.conflict {
                anyhow::bail!("{} -> {} [{}] [{}]", case.input, found.decision, found.surface, found.conflict);
            }
            structural += 1;
            match found.decision {
                "refused" => refused += 1,
                "missing" => missing += 1,
                _ => {}
            }
            continue;
        }
        if !eligible(case.input) {
            if case.kind != Kind::Unknown {
                anyhow::bail!("a paraphrase was skipped: {}", case.input);
            }
            skipped += 1;
            continue;
        }
        if case.kind == Kind::Unknown {
            anyhow::bail!("an unknown input opened the reader: {}", case.input);
        }
        let reading = reader.read_one(case.input)?;
        let predicted = format!("{}|{}|{}|{}", reading.entity, reading.context, reading.relation, reading.outcome);
        let (want_entity, want_context, want_relation, want_outcome) = split_fields(case.fields);
        if reading.entity == want_entity {
            entity += 1;
        }
        if reading.context == want_context {
            context += 1;
        }
        if reading.relation == want_relation {
            relation += 1;
        }
        if reading.outcome == want_outcome {
            outcome += 1;
        }
        let matched = predicted == case.fields;
        if matched {
            exact += 1;
        }
        let admit = reading.mapped && reading.confidence >= ADMIT_AT;
        println!(
            "  {} predicted [{predicted}] expected [{}] confidence {:.3} admitted {}",
            case.input, case.fields, reading.confidence, admit
        );
        if admit {
            if !matched || case.kind != Kind::Paraphrase {
                false_admits += 1;
            }
            let (entity, context, relation, outcome) = split_fields(&predicted);
            let _ = session.admit_neural(entity, context, relation, outcome);
            if session.standing(entity, context, relation, outcome) == Some("unverified") {
                kept.push(predicted);
            }
        } else {
            withheld += 1;
        }
    }
    kept.sort();
    kept.dedup();
    std::fs::write(dir.join(KEPT), kept.join("\n"))?;
    session.save(&dir.join(LEDGER))?;
    println!(
        "structural {structural}/60 refused {refused} missing {missing} unknown skipped {skipped} withheld {withheld} entity {entity}/20 context {context}/20 relation {relation}/20 outcome {outcome}/20 exact {exact}/20 admitted {} false admissions {false_admits} loads {} unloads {} forwards {} structural while loaded {structural_while_loaded} parameters {}",
        kept.len(),
        reader.loads,
        reader.unloads,
        reader.forwards,
        reader.parameters
    );
    if structural != 60 || skipped != 20 || reader.loads != 20 || reader.unloads != 20 || structural_while_loaded != 0 || reader.parameters != LEADING_PARAMETERS || false_admits != 0 || first_neural(&order) >= last_structural(&order) {
        anyhow::bail!("the fieldscore read did not hold");
    }
    for line in &kept {
        let (entity, context, relation, outcome) = split_fields(line);
        if session.standing(entity, context, relation, outcome) == Some("consistent") {
            anyhow::bail!("a confident reading was asserted");
        }
    }
    println!("PASS: the fieldscore read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let mut session = Session::load(&dir.join(LEDGER))?;
    for case in route::cases().iter().filter(|case| case.route == "structural") {
        let Some(found) = session.ask(case.input) else {
            anyhow::bail!("structural answer missing: {}", case.input);
        };
        if found.decision != case.decision || found.surface != case.surface || found.conflict != case.conflict {
            anyhow::bail!("structural answer changed: {}", case.input);
        }
    }
    let kept_text = std::fs::read_to_string(dir.join(KEPT)).unwrap_or_default();
    let kept: Vec<&str> = kept_text.lines().filter(|line| !line.is_empty()).collect();
    for line in &kept {
        let (entity, context, relation, outcome) = split_fields(line);
        if session.standing(entity, context, relation, outcome) != Some("unverified") {
            anyhow::bail!("retained reading missing: {line}");
        }
    }
    for case in route::cases().iter().filter(|case| case.kind == Kind::Paraphrase) {
        let (entity, context, relation, outcome) = split_fields(case.fields);
        let standing = session.standing(entity, context, relation, outcome);
        if kept.contains(&case.fields) {
            if standing != Some("unverified") {
                anyhow::bail!("kept paraphrase was not unverified: {}", case.fields);
            }
        } else if standing.is_some() {
            anyhow::bail!("an unkept paraphrase was stored: {}", case.fields);
        }
    }
    println!("=== FIELDSCORE RELOAD v0.10.29 ===");
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("retained {}.", kept.len());
    println!("PASS: the fieldscore reload held.");
    Ok(())
}

fn split_fields(fields: &str) -> (&str, &str, &str, &str) {
    let mut parts = fields.split('|');
    (parts.next().unwrap_or(""), parts.next().unwrap_or(""), parts.next().unwrap_or(""), parts.next().unwrap_or(""))
}

fn eligible(sentence: &str) -> bool {
    sentence.split_whitespace().any(|word| {
        let word = word.trim_matches(|mark: char| !mark.is_ascii_alphanumeric());
        CONTENT.contains(&word)
    })
}

fn shuffled() -> Vec<route::Case> {
    let mut items = route::cases();
    let mut state = SEED;
    for index in (1..items.len()).rev() {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let choice = (state >> 33) as usize % (index + 1);
        items.swap(index, choice);
    }
    items
}

fn first_neural(order: &[route::Case]) -> usize {
    order.iter().position(|case| case.kind == Kind::Paraphrase).unwrap_or(order.len())
}

fn last_structural(order: &[route::Case]) -> usize {
    order.iter().rposition(|case| case.route == "structural").unwrap_or(0)
}

fn spawn(exe: &Path, root: &Path, command: &str) -> Result<String> {
    let child = std::process::Command::new(exe).arg(command).current_dir(root).output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
    if !child.status.success() {
        anyhow::bail!("{command} failed: {text}");
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::{eligible, first_neural, last_structural, shuffled, ADMIT_AT};
    use crate::foundation::Session;
    use crate::route::{self, Kind};

    #[test]
    fn the_order_is_mixed_and_admission_does_not_read_the_answer() {
        let order = shuffled();
        assert!(first_neural(&order) < last_structural(&order));
        assert_eq!(order.iter().filter(|case| case.kind == Kind::Unknown && eligible(case.input)).count(), 0);
        assert_eq!(order.iter().filter(|case| case.kind == Kind::Paraphrase && eligible(case.input)).count(), 20);
        let mut session = Session::blank();
        route::prepare(&mut session).unwrap();
        for case in order.iter().filter(|case| case.route == "structural") {
            let found = session.ask(case.input).unwrap();
            assert_eq!(found.decision, case.decision, "{}", case.input);
            assert_eq!(found.surface, case.surface, "{}", case.input);
            assert_eq!(found.conflict, case.conflict, "{}", case.input);
        }
        assert!((ADMIT_AT - 0.90).abs() < f32::EPSILON);
        let negation_is_the_weak_field = [0.40, 0.99, 0.99, 0.99, 0.99];
        let confidence = crate::compiler::field_confidence(negation_is_the_weak_field);
        assert!((confidence - 0.40).abs() < 1e-5);
        assert!(confidence < ADMIT_AT);
        let mut answered = 0usize;
        let mut refused = 0usize;
        let mut missing = 0usize;
        let mut unanswered = 0usize;
        for case in route::cases() {
            match session.ask(case.input) {
                Some(found) => {
                    assert_eq!(case.route, "structural", "{}", case.input);
                    assert_eq!(found.decision, case.decision, "{}", case.input);
                    match found.decision {
                        "reconstructed" | "qualified" => answered += 1,
                        "refused" => refused += 1,
                        "missing" => missing += 1,
                        other => panic!("unexpected structural decision {other}"),
                    }
                }
                None => unanswered += 1,
            }
        }
        assert_eq!(answered, 22);
        assert_eq!(refused, 14);
        assert_eq!(missing, 24);
        assert_eq!(unanswered, 40);
    }
}
