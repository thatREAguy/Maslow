//! v0.10.131. The slot loss and the byte decoder stay.
//! One arm trains on the existing lesson. The other trains on a larger matched-pair lexicon.
//! Three seeds change order only. They are not three initializations.
//! The new sealed pairs are the gate. The inspected holdout is not scored.

use crate::ablate::FRESH;
use crate::budget::holdout;
use crate::compiler::{exposure_counts, train_slot, trained_sentences, FieldPoint, LocalModel, SpanRow};
use crate::cross::{wide, Row};
use crate::even::UNTOUCHED;
use crate::foundation::{structurally_parsed, BoundClaim, Session, LEADING_PARAMETERS, LEADING_READER};
use crate::own::{blank, flip, lesson, HELD};
use crate::paired::{order_rows, ILLUSTRATIVE, RESERVED};
use crate::route::{seated, ServeMode, OWN_FILE};
use anyhow::{bail, Result};
use std::collections::BTreeSet;
use std::path::Path;

const STEPS: u32 = 200;
const SEEDS: [u64; 3] = [0, 1, 2];
const SEALED: usize = 64;
const PAIRS: usize = 32;
const COLORS: [&str; 8] = ["blue", "green", "white", "black", "yellow", "gray", "dark", "orange"];
pub(crate) const ENTITIES: [&str; 84] = [
    "agar", "aloe", "alum", "ambo", "anil", "ankh", "apse", "aril",
    "arum", "axon", "bole", "burl", "cade", "calx", "cask", "caul",
    "cist", "clew", "clod", "clot", "coir", "cone", "cork", "corm",
    "cosh", "culm", "cusp", "dado", "dais", "dart", "dirk", "dram",
    "drey", "dulse", "ewer", "eyas", "fane", "farl", "fife", "flan",
    "flaw", "foil", "furl", "gaff", "gall", "ghat", "gild", "gimp",
    "girn", "girt", "goad", "gobo", "grue", "gyle", "haft", "hale",
    "hasp", "helm", "hilt", "hove", "huck", "hulk", "ilex", "iris",
    "iron", "jade", "jape", "jasp", "jink", "jowl", "kame", "keel",
    "kerf", "kist", "knag", "knur", "kris", "lath", "lava", "leek",
    "lees", "lint", "luff", "luge",
];
pub(crate) const PLACES: [&str; 42] = [
    "balk", "dene", "foss", "keld", "kyle", "rath", "rean", "vlei",
    "coed", "howe", "howf", "yair", "brae", "burn", "dook", "dyke",
    "haaf", "hope", "nab", "pow", "wath", "syke", "minn", "poll",
    "aits", "eyre", "ings", "mach", "nant", "ouse", "pang", "quag",
    "ruel", "sarn", "toft", "uig", "vaal", "yare", "bryn", "glyn",
    "neap", "ooze",
];
const SEAL_ENTITIES: [&str; 32] = [
    "nard", "nave", "nide", "nock", "oboe", "ogee", "okra", "oleo",
    "olpe", "onyx", "opal", "orle", "orzo", "pall", "pelf", "pelt",
    "peri", "pier", "pile", "pith", "plow", "pram", "proa", "pulp",
    "quern", "raft", "rand", "rasp", "ream", "reek", "rial", "rind",
];
const SEAL_PLACES: [&str; 32] = [
    "scaw", "unst", "venn", "wham", "clee", "cloy", "cram", "cult",
    "dail", "dour", "drum", "erne", "fann", "gale", "garv", "illa",
    "inse", "jura", "kesh", "lade", "lern", "mael", "mawd", "nith",
    "orma", "pele", "rann", "rias", "skye", "slie", "stob", "zawn",
];

struct Arm {
    label: char,
    lesson: &'static str,
}

const ARMS: [Arm; 2] = [
    Arm { label: 'A', lesson: "existing" },
    Arm { label: 'B', lesson: "diverse" },
];

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v01131_spread");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let stored = root.join(checkpoint.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?);
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let locked_before = std::fs::read(&checkpoint)?;
    let already = dir.join(OWN_FILE).is_file();
    let exe = std::env::current_exe()?;
    println!("=== SPREAD v0.10.131 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The locked file is not the trained file.");
    println!("Two lessons. Three seeds change order only. The new sealed pairs are the gate.");
    let read = spawn(&exe, &root, "spread-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before || std::fs::read(&checkpoint)? != locked_before { bail!("the locked reader changed") }
    if !read.contains("loss slot true. decoder byte true.")
        || !read.contains("seeds order only. initialization shared true.")
        || !read.contains("eight sentence gate false. inspected holdout not scored.")
        || !read.contains("rule added false. frame path false.")
        || !read.contains("parameters 70235.")
        || !read.contains("PASS: the spread read held.")
    {
        bail!("spread read did not hold")
    }
    let reload = spawn(&exe, &root, "spread-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the spread reload held.") {
        bail!("spread reload did not hold")
    }
    let mut winners = Vec::new();
    for arm in ARMS {
        let mut ready = true;
        for seed in SEEDS {
            let mark = format!("arm {} seed {seed}", arm.label);
            let named = read.contains(&format!("{mark} candidate true."));
            let verified = reload.contains(&format!("{mark} contradiction blocked {PAIRS}.")) && reload.contains(&format!("{mark} verified true."));
            if named && !verified { bail!("the {mark} contradiction test did not pass") }
            if !named || !verified { ready = false; }
        }
        if ready { winners.push(arm.label); }
    }
    if winners.len() == 1 {
        let label = winners[0];
        let lesson = ARMS.iter().find(|arm| arm.label == label).expect("arm").lesson;
        let from = root.join(weight_name(lesson, 0));
        if !from.is_file() { bail!("the matched reader was not written") }
        std::fs::copy(&from, dir.join(OWN_FILE))?;
        match seated(dir) {
            Some((path, ServeMode::Own)) if path == dir.join(OWN_FILE) => {}
            _ => bail!("route did not open the arm that passed"),
        }
        println!("service file installed {label} seed 0. every seed exact true. installed after contradiction true.");
    } else {
        if !already && dir.join(OWN_FILE).is_file() { let _ = std::fs::remove_file(dir.join(OWN_FILE)); }
        if winners.len() > 1 { println!("two arms passed. service file installed false."); }
        else { println!("service file installed false. one seed is not enough."); }
    }
    println!("PASS: the spread protocol held. A lexicon is not a larger model.");
    println!("This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let existing = lesson()?;
    let diverse = diverse_lesson()?;
    let sealed = sealed();
    let trained = trained_sentences().into_iter().collect();
    guard(&existing, &diverse, &sealed, &trained)?;
    let before = std::fs::read(&path)?;
    let (existing_entities, existing_contexts, existing_outcomes) = types(&existing);
    let (diverse_entities, diverse_contexts, diverse_outcomes) = types(&diverse);
    println!("loss slot true. decoder byte true. blocks 1. window 32. parameters {LEADING_PARAMETERS}. train steps {STEPS}. seeds 3.");
    println!("seeds order only. initialization shared true. three seeds are not three initializations.");
    println!("rule added false. frame path false. eight sentence gate false. inspected holdout not scored.");
    println!("existing entities {existing_entities}. contexts {existing_contexts}. outcomes {existing_outcomes}. rows {}.", existing.len());
    println!("diverse entities {diverse_entities}. contexts {diverse_contexts}. outcomes {diverse_outcomes}. rows {}.", diverse.len());
    println!("outcomes shared true. entities shared false. contexts shared false.");
    println!("sealed pairs {PAIRS}. sealed sentences {SEALED}. held 8. held not the gate.");
    for seed in SEEDS {
        for arm in ARMS {
            let rows = if arm.lesson == "existing" { &existing } else { &diverse };
            let ordered = order_rows(rows, seed, false)?;
            if seed == 0 && ordered.iter().zip(rows.iter()).any(|(left, right)| left.sentence != right.sentence) { bail!("seed 0 shuffled the lesson") }
            let (positive, negative) = exposure_counts(&ordered, STEPS);
            if positive != 800 || negative != 800 { bail!("the exposure moved") }
            println!("arm {} lesson {} seed {seed} positive {positive}. negative {negative}. unshuffled {}.", arm.label, arm.lesson, seed == 0);
            let file = dir.join(weight_name(arm.lesson, seed));
            let note = train_slot(&path, &file, &ordered, STEPS)?;
            if !note.source_unchanged || note.parameters != LEADING_PARAMETERS || note.steps != STEPS || note.window != 32 { bail!("the arm {} train moved", arm.label) }
            if std::fs::read(&path)? != before { bail!("the locked file moved during training") }
            let model = LocalModel::open(&file)?;
            if model.parameters() != LEADING_PARAMETERS { bail!("a trained file changed size") }
            let score = score(&model, &sealed, seed == 0, arm.label)?;
            let held = score_held(&model)?;
            println!(
                "arm {} lesson {} seed {seed} sealed mean {} of {SEALED}. sum {} of {SEALED}. affirmative mean {} of 32. negative mean {} of 32. pairs mean {} of {PAIRS}. pairs sum {} of {PAIRS}. operation is mean {} of 32. operation is sum {} of 32. operation not mean {} of 32. operation not sum {} of 32. false affirmation mean {} of 32. false affirmation sum {} of 32. abstain mean {} of {SEALED}. abstain sum {} of {SEALED}. negative abstain mean {} of 32. negative other mean {} of 32.",
                arm.label, arm.lesson, score.mean, score.sum, score.affirmative_mean, score.negative_mean, score.pairs_mean, score.pairs_sum, score.operation_is_mean, score.operation_is_sum, score.operation_not_mean, score.operation_not_sum, score.false_mean, score.false_sum, score.abstain_mean, score.abstain_sum, score.negative_abstain_mean, score.negative_other_mean
            );
            println!("arm {} seed {seed} held mean {} of 8. sum {} of 8. held not the gate.", arm.label, held.0, held.1);
            if score.mean != SEALED || score.sum != SEALED {
                println!("arm {} seed {seed} documents applied false. admitted 0. arm {} seed {seed} candidate false.", arm.label, arm.label);
                continue;
            }
            let mut session = Session::blank();
            let mut admitted = 0usize;
            for point in &score.decoded {
                if point.relation != "is" { continue; }
                retain(&mut session, point)?;
                admitted += 1;
            }
            if admitted != PAIRS { bail!("an affirmative reading was not retained") }
            session.save(&dir.join(memory_name(arm.label, seed)))?;
            println!("arm {} seed {seed} documents applied true. admitted {admitted}. polarity partner stored false. held stored false. arm {} seed {seed} candidate true.", arm.label, arm.label);
        }
    }
    if std::fs::read(&path)? != before { bail!("the locked file moved") }
    println!("neural proposal admitted 0. promoted false. leading bytes unchanged true.");
    println!("PASS: the spread read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    for arm in ARMS {
        for seed in SEEDS {
            verify(dir, arm.label, seed)?;
        }
    }
    println!("parameters {LEADING_PARAMETERS}.");
    println!("PASS: the spread reload held.");
    Ok(())
}

struct Tally {
    mean: usize,
    sum: usize,
    affirmative_mean: usize,
    negative_mean: usize,
    pairs_mean: usize,
    pairs_sum: usize,
    operation_is_mean: usize,
    operation_is_sum: usize,
    operation_not_mean: usize,
    operation_not_sum: usize,
    false_mean: usize,
    false_sum: usize,
    abstain_mean: usize,
    abstain_sum: usize,
    negative_abstain_mean: usize,
    negative_other_mean: usize,
    decoded: Vec<FieldPoint>,
}

fn score(model: &LocalModel, rows: &[Row], print_miss: bool, arm: char) -> Result<Tally> {
    let mut tally = Tally {
        mean: 0, sum: 0, affirmative_mean: 0, negative_mean: 0, pairs_mean: 0, pairs_sum: 0,
        operation_is_mean: 0, operation_is_sum: 0, operation_not_mean: 0, operation_not_sum: 0,
        false_mean: 0, false_sum: 0, abstain_mean: 0, abstain_sum: 0, negative_abstain_mean: 0, negative_other_mean: 0,
        decoded: Vec::new(),
    };
    if rows.len() != SEALED { bail!("the sealed set moved") }
    for pair in rows.chunks(2) {
        let mut mean_both = true;
        let mut sum_both = true;
        for row in pair {
            let (sum, mean) = model.point_split(&row.sentence)?;
            let mean_exact = same(&mean, row);
            let sum_exact = same(&sum, row);
            if mean_exact { tally.mean += 1; } else { mean_both = false; }
            if sum_exact { tally.sum += 1; } else { sum_both = false; }
            if mean_exact && row.relation == "is" { tally.affirmative_mean += 1; }
            if mean_exact && row.relation == "is not" { tally.negative_mean += 1; }
            if row.relation == "is" && mean.operation == "is" { tally.operation_is_mean += 1; }
            if row.relation == "is" && sum.operation == "is" { tally.operation_is_sum += 1; }
            if row.relation == "is not" && mean.operation == "not" { tally.operation_not_mean += 1; }
            if row.relation == "is not" && sum.operation == "not" { tally.operation_not_sum += 1; }
            if row.relation == "is not" && mean.relation == "is" { tally.false_mean += 1; }
            if row.relation == "is not" && sum.relation == "is" { tally.false_sum += 1; }
            if mean.relation.is_empty() { tally.abstain_mean += 1; }
            if sum.relation.is_empty() { tally.abstain_sum += 1; }
            if row.relation == "is not" && mean.relation.is_empty() { tally.negative_abstain_mean += 1; }
            if row.relation == "is not" && !mean.relation.is_empty() && mean.relation != "is" && mean.relation != "is not" { tally.negative_other_mean += 1; }
            if mean_exact && sum_exact {
                tally.decoded.push(FieldPoint {
                    entity: mean.entity.clone(),
                    context: mean.context.clone(),
                    relation: mean.relation.clone(),
                    outcome: mean.outcome.clone(),
                    operation: mean.operation.clone(),
                });
            }
            if print_miss && !(mean_exact && sum_exact) {
                println!(
                    "spread seed 0 arm {arm} `{}` mean {}|{}|{}|{} sum {}|{}|{}|{} operation mean {} operation sum {} gold {}|{}|{}|{}",
                    row.sentence,
                    blank(&mean.entity), blank(&mean.context), blank(&mean.relation), blank(&mean.outcome),
                    blank(&sum.entity), blank(&sum.context), blank(&sum.relation), blank(&sum.outcome),
                    blank(&mean.operation), blank(&sum.operation),
                    row.entity, row.context, row.relation, row.outcome
                );
            }
        }
        if mean_both { tally.pairs_mean += 1; }
        if sum_both { tally.pairs_sum += 1; }
    }
    Ok(tally)
}

fn score_held(model: &LocalModel) -> Result<(usize, usize)> {
    let mut mean_full = 0usize;
    let mut sum_full = 0usize;
    for row in HELD {
        let (sum, mean) = model.point_split(row.sentence)?;
        if mean.entity == row.entity && mean.context == row.context && mean.relation == row.relation && mean.outcome == row.outcome { mean_full += 1; }
        if sum.entity == row.entity && sum.context == row.context && sum.relation == row.relation && sum.outcome == row.outcome { sum_full += 1; }
    }
    Ok((mean_full, sum_full))
}

fn retain(session: &mut Session, point: &FieldPoint) -> Result<()> {
    let claim = || BoundClaim { entity: point.entity.clone(), context: point.context.clone(), relation: point.relation.clone(), outcome: point.outcome.clone() };
    let one = format!("document one\n{}|{}|{}|{}\n", point.entity, point.context, point.relation, point.outcome);
    let two = format!("document two\n{}|{}|{}|{}\n", point.entity, point.context, point.relation, point.outcome);
    if session.note_bound(one.as_bytes(), &[claim()]).is_none() { bail!("the first document did not enter") }
    if session.standing(&point.entity, &point.context, &point.relation, &point.outcome) == Some("consistent") { bail!("one witness was enough") }
    if session.note_bound(one.as_bytes(), &[claim()]).is_some() { bail!("a copy counted") }
    if session.note_bound(two.as_bytes(), &[claim()]).is_none() { bail!("the second document did not enter") }
    if session.standing(&point.entity, &point.context, &point.relation, &point.outcome) != Some("consistent") { bail!("two documents did not make the fact consistent") }
    Ok(())
}

fn verify(dir: &Path, label: char, seed: u64) -> Result<()> {
    let memory = dir.join(memory_name(label, seed));
    let mark = format!("arm {label} seed {seed}");
    if !memory.exists() {
        println!("{mark} contradiction not reached. {mark} verified false.");
        return Ok(());
    }
    let mut session = Session::load(&memory)?;
    let mut blocked = 0usize;
    for row in sealed().into_iter().filter(|row| row.relation == "is") {
        if session.standing(row.entity, row.context, row.relation, row.outcome) != Some("consistent") { bail!("a decoded fact was not consistent") }
        let against = BoundClaim { entity: row.entity.into(), context: row.context.into(), relation: flip(row.relation).into(), outcome: row.outcome.into() };
        let bytes = format!("document three\n{}|{}|{}|{}\n", row.entity, row.context, flip(row.relation), row.outcome);
        if session.note_bound(bytes.as_bytes(), &[against]).is_none() { bail!("the contradicting document did not enter") }
        if session.standing(row.entity, row.context, row.relation, row.outcome) == Some("consistent") { bail!("one contradiction did not block the fact") }
        blocked += 1;
    }
    if blocked != PAIRS { bail!("a retained fact was not blocked") }
    println!("{mark} contradiction blocked {blocked}. {mark} verified true.");
    Ok(())
}

pub(crate) fn diverse_lesson() -> Result<Vec<SpanRow>> {
    let mut rows = Vec::with_capacity(ENTITIES.len() * COLORS.len() * 2);
    for (entity_index, entity) in ENTITIES.iter().enumerate() {
        for (color_index, color) in COLORS.iter().enumerate() {
            let place = PLACES[(entity_index * COLORS.len() + color_index) % PLACES.len()];
            rows.push(SpanRow { sentence: format!("{entity} is {color} at {place}"), entity: (*entity).into(), context: place.into(), outcome: (*color).into() });
            rows.push(SpanRow { sentence: format!("{entity} is not {color} at {place}"), entity: (*entity).into(), context: place.into(), outcome: (*color).into() });
        }
    }
    if rows.len() != lesson()?.len() { bail!("the diverse lesson is not the same length") }
    Ok(rows)
}

pub(crate) fn sealed() -> Vec<Row> {
    let mut rows = Vec::with_capacity(SEALED);
    for index in 0..SEAL_ENTITIES.len() {
        let entity = SEAL_ENTITIES[index];
        let context = SEAL_PLACES[index];
        let outcome = COLORS[index % COLORS.len()];
        rows.push(Row { sentence: format!("{entity} is {outcome} at {context}"), entity, context, relation: "is", outcome });
        rows.push(Row { sentence: format!("{entity} is not {outcome} at {context}"), entity, context, relation: "is not", outcome });
    }
    rows
}

fn guard(existing: &[SpanRow], diverse: &[SpanRow], sealed_rows: &[Row], trained: &BTreeSet<&str>) -> Result<()> {
    if sealed_rows.len() != SEALED || HELD.len() != 8 { bail!("a suite moved") }
    let (existing_entities, existing_contexts, existing_outcomes) = types(existing);
    let (diverse_entities, diverse_contexts, diverse_outcomes) = types(diverse);
    if (existing_entities, existing_contexts, existing_outcomes) != (14, 6, 8) { bail!("the existing lesson changed") }
    if (diverse_entities, diverse_contexts, diverse_outcomes) != (84, 42, 8) { bail!("the diverse lesson is not more lexical") }
    if diverse_entities <= existing_entities || diverse_contexts <= existing_contexts { bail!("the diverse lesson did not add types") }
    if existing_outcomes != diverse_outcomes { bail!("the outcome set moved") }
    let mut seen = BTreeSet::new();
    for word in ENTITIES.iter().chain(PLACES.iter()).chain(SEAL_ENTITIES.iter()).chain(SEAL_PLACES.iter()) {
        if !seen.insert(*word) { bail!("{word} was used twice") }
        if COLORS.contains(word) || matches!(*word, "is" | "not" | "at") { bail!("{word} is a closed word") }
    }
    let existing_words = role_words(existing);
    let diverse_words = role_words(diverse);
    if existing_words.intersection(&diverse_words).next().is_some() { bail!("a diverse word is in the existing lesson") }
    let older = older_words();
    let mut session = Session::blank();
    for pair in sealed_rows.chunks(2) {
        let positive = &pair[0];
        let negative = &pair[1];
        if negative.sentence != positive.sentence.replacen(" is ", " is not ", 1) { bail!("a sealed pair changed more than polarity") }
        if positive.entity != negative.entity || positive.context != negative.context || positive.outcome != negative.outcome { bail!("a sealed pair changed a role") }
        for row in [positive, negative] {
            if row.sentence.len() > 32 { bail!("a sealed sentence is over 32 bytes") }
            if trained.contains(row.sentence.as_str()) || structurally_parsed(&row.sentence) { bail!("a sealed sentence was already readable") }
            if session.admit_evidence(&row.sentence) || session.supply_structural(&row.sentence) { bail!("the parser wrote a sealed sentence") }
            if existing_words.contains(row.entity) || existing_words.contains(row.context) { bail!("a sealed word was in the existing lesson") }
            if diverse_words.contains(row.entity) || diverse_words.contains(row.context) { bail!("a sealed word was in the diverse lesson") }
            if older.contains(row.entity) || older.contains(row.context) { bail!("a sealed word was already used") }
        }
    }
    for row in diverse {
        if row.sentence.len() > 32 || structurally_parsed(&row.sentence) { bail!("a diverse sentence was already readable") }
        if session.admit_evidence(&row.sentence) || session.supply_structural(&row.sentence) { bail!("the parser wrote a diverse sentence") }
    }
    for outcome in COLORS {
        if sealed_rows.iter().filter(|row| row.outcome == outcome && row.relation == "is").count() != 4 { bail!("{outcome} is missing a polarity") }
        if sealed_rows.iter().filter(|row| row.outcome == outcome && row.relation == "is not").count() != 4 { bail!("{outcome} is missing a polarity") }
    }
    let (positive, negative) = exposure_counts(existing, STEPS);
    if positive != 800 || negative != 800 { bail!("the existing exposure moved") }
    let (positive, negative) = exposure_counts(diverse, STEPS);
    if positive != 800 || negative != 800 { bail!("the diverse exposure moved") }
    Ok(())
}

fn older_words() -> BTreeSet<&'static str> {
    let mut words = BTreeSet::new();
    for row in HELD.iter().chain(FRESH.iter()).chain(RESERVED.iter()).chain(UNTOUCHED.iter()) {
        words.insert(row.entity);
        words.insert(row.context);
    }
    for row in wide().iter().chain(holdout().iter()) {
        words.insert(row.entity);
        words.insert(row.context);
    }
    for word in ILLUSTRATIVE {
        words.insert(*word);
    }
    for word in ["flint", "cedar", "wool", "reed", "slate", "pond", "clay", "bark", "frost", "mist", "glen", "shale", "birch", "flax", "gorse", "pine", "moss", "sedge", "quartz", "peat", "ember", "linen", "chert", "yew", "silt", "thorn", "mica", "fern", "grass", "snow", "sky", "sun", "coal", "oak", "dawn", "dusk", "noon", "day", "night", "clouds"] {
        words.insert(word);
    }
    words
}

pub(crate) fn uses_content(word: &str) -> bool {
    ENTITIES.contains(&word) || PLACES.contains(&word) || SEAL_ENTITIES.contains(&word) || SEAL_PLACES.contains(&word)
}

fn role_words(rows: &[SpanRow]) -> BTreeSet<&str> {
    let mut words = BTreeSet::new();
    for row in rows {
        words.insert(row.entity.as_str());
        words.insert(row.context.as_str());
    }
    words
}

fn types(rows: &[SpanRow]) -> (usize, usize, usize) {
    let mut entities = BTreeSet::new();
    let mut contexts = BTreeSet::new();
    let mut outcomes = BTreeSet::new();
    for row in rows {
        entities.insert(row.entity.as_str());
        contexts.insert(row.context.as_str());
        outcomes.insert(row.outcome.as_str());
    }
    (entities.len(), contexts.len(), outcomes.len())
}

fn same(point: &FieldPoint, row: &Row) -> bool {
    point.entity == row.entity && point.context == row.context && point.relation == row.relation && point.outcome == row.outcome
}

fn weight_name(lesson: &str, seed: u64) -> String { format!("maslow_v01131_{lesson}_{seed}.safetensors") }
fn memory_name(label: char, seed: u64) -> String { format!("maslow_v01131_{label}_{seed}.json") }

fn spawn(exe: &Path, root: &Path, command: &str) -> Result<String> {
    let child = std::process::Command::new(exe).arg(command).current_dir(root).output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
    if !child.status.success() { bail!("{command} failed: {text}") }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_diverse_lesson_adds_types_and_the_sealed_pairs_are_new() {
        let existing = lesson().unwrap();
        let diverse = diverse_lesson().unwrap();
        let rows = sealed();
        let trained = trained_sentences().into_iter().collect();
        guard(&existing, &diverse, &rows, &trained).unwrap();
        assert_eq!(existing.len(), diverse.len());
        assert_eq!(rows.len(), 64);
        assert!(rows.chunks(2).all(|pair| pair[1].sentence == pair[0].sentence.replacen(" is ", " is not ", 1)));
        for seed in SEEDS {
            for rows in [&existing, &diverse] {
                let ordered = order_rows(rows, seed, false).unwrap();
                let (positive, negative) = exposure_counts(&ordered, STEPS);
                assert_eq!((positive, negative), (800, 800));
                if seed == 0 { assert!(ordered.iter().zip(rows.iter()).all(|(left, right)| left.sentence == right.sentence)); }
            }
        }
        let entity_rows = |word: &str| diverse.iter().filter(|row| row.entity == word).count();
        let context_rows = |word: &str| diverse.iter().filter(|row| row.context == word).count();
        assert!(ENTITIES.iter().all(|word| entity_rows(word) == 16));
        assert!(PLACES.iter().all(|word| context_rows(word) == 32));
        assert_eq!(candidate(64, 64, 8), candidate(64, 64, 0));
        assert!(candidate(64, 64, 0));
        assert!(!candidate(63, 64, 8));
        let mut session = Session::blank();
        let affirmative = FieldPoint { entity: "nard".into(), context: "scaw".into(), relation: "is".into(), outcome: "blue".into(), operation: "is".into() };
        retain(&mut session, &affirmative).unwrap();
        assert_eq!(session.standing("nard", "scaw", "is", "blue"), Some("consistent"));
        let negative = FieldPoint { entity: "nard".into(), context: "scaw".into(), relation: "is not".into(), outcome: "blue".into(), operation: "not".into() };
        assert!(retain(&mut session, &negative).is_err());
    }

    fn candidate(mean: usize, sum: usize, held: usize) -> bool {
        let _held = held;
        mean == SEALED && sum == SEALED
    }
}
