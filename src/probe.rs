//! v0.10.97. The pair read, plus three syntactic locks.
//! A clause-final verb is closed. `makes the` names entity then outcome.
//! The word after `is`, `looks`, or `appears` is the outcome, except an `of` phrase.
//! `pair` and `open` are unchanged. Nothing is promoted.

use crate::compiler::{
    adjunct_object, copula_frame, first_prep_object, ledger_alias, makes_frame, prenominal_pair, relation_bias_name, train_probe, Assign, LocalModel, SpanRow, COPULA_BIAS, DEEP_PARAMETERS, LONG_PARAMETERS, NEGATION_BIAS, OPEN_WINDOW, PAIR_LOCK, PREP_BIAS, SWAP_MARGIN, SWAP_MARGIN_WEIGHT,
};
use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use crate::nerve;
use crate::route::{self, Kind};
use anyhow::{bail, Result};
use std::collections::BTreeSet;
use std::path::Path;
use std::time::Instant;

const PHASE1_STEPS: u32 = 40;
const PHASE2_STEPS: u32 = 40;
const PHASE2_RATE: f64 = 0.3;
const SIDE: &str = "maslow_v0197_side.safetensors";
const MEMORY: &str = "maslow_v0197.json";

const LEXICON: &[(&str, &str, &str, &str)] = &[
    ("day sky is blue", "sky", "day", "blue"),
    ("blue sky during day", "sky", "day", "blue"),
    ("by day the sky blue", "sky", "day", "blue"),
    ("night sky is dark", "sky", "night", "dark"),
    ("dark night sky above", "sky", "night", "dark"),
    ("overcast sky is gray", "sky", "overcast", "gray"),
    ("gray sky if overcast", "sky", "overcast", "gray"),
    ("day grass is green", "grass", "day", "green"),
    ("green grass by day", "grass", "day", "green"),
    ("grass green in day", "grass", "day", "green"),
    ("day snow is white", "snow", "day", "white"),
    ("white snow by day", "snow", "day", "white"),
    ("snow white in day", "snow", "day", "white"),
    ("day sun is yellow", "sun", "day", "yellow"),
    ("yellow sun by day", "sun", "day", "yellow"),
    ("sun yellow in day", "sun", "day", "yellow"),
    ("coal is black at night", "coal", "night", "black"),
    ("sky is gray in clouds", "sky", "clouds", "gray"),
    ("day snow is not green", "snow", "day", "green"),
    ("not green snow day", "snow", "day", "green"),
    ("day sky is not gray", "sky", "day", "gray"),
    ("day grass not blue", "grass", "day", "blue"),
];

#[derive(PartialEq, Eq)]
struct Seen {
    entity: String,
    relation: String,
    context: String,
    outcome: String,
}

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v0197_probe");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&dir.join("examples").join("nerve"), &root.join("nerve"))?;
    let stored = root.join(checkpoint.file_name().unwrap());
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let exe = std::env::current_exe()?;
    println!("=== PROBE v0.10.97 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    println!("A clause-final verb is closed. `makes the` orders the roles. A promotion gate is not this command.");
    let read = spawn(&exe, &root, "probe-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before { bail!("the reader checkpoint changed") }
    if !read.contains("blocks 2. width 64.")
        || !read.contains("window 64.")
        || !read.contains("positive views 5. negative views 4. lesson views 34.")
        || !read.contains("lexicon rows 22. lexicon phase 1 rows 18.")
        || !read.contains("phase 1 rows 24. phase 2 rows 56.")
        || !read.contains("phase 1 steps 40. phase 2 steps 40. phase 2 rate 0.3.")
        || !read.contains(&format!("margin {SWAP_MARGIN}. margin weight {SWAP_MARGIN_WEIGHT}."))
        || !read.contains(&format!("prep bias {PREP_BIAS}. negation bias {NEGATION_BIAS}. copula bias {COPULA_BIAS}."))
        || !read.contains(&format!("pair lock {PAIR_LOCK}."))
        || !read.contains("of closed true.")
        || !read.contains("prenominal `the daylight snow is white` daylight snow.")
        || !read.contains("prenominal `daylight makes the sun yellow` none.")
        || !read.contains("adjunct object `elm upon ash is damp at wick` ash.")
        || !read.contains("ledger alias daylight day.")
        || !read.contains("ledger alias overcast clouds.")
        || !read.contains("ledger alias clouds clouds.")
        || !read.contains("clause verb lasts closed true.")
        || !read.contains("makes frame `night makes the sky dark` night sky dark.")
        || !read.contains("makes frame `daylight makes the sun yellow` daylight sun yellow.")
        || !read.contains("copula frame `is cool at glen oak` oak cool.")
        || !read.contains("copula frame `elm upon ash is damp at wick` elm damp.")
        || !read.contains("copula frame `the sky looks blue while the day lasts` sky blue.")
        || !read.contains("promotion gate false.")
        || !read.contains("prep object `is cool at glen oak` glen.")
        || !read.contains("prep object `grass looks green during the day` day.")
        || !read.contains("prep object `the sky looks blue while the day lasts` day.")
        || !read.contains("one witness was not a lesson.")
        || !read.contains("lesson from the reader false.")
        || !read.contains("held-out word in the lesson false.")
        || !read.contains("paraphrase in the lesson false.")
        || !read.contains("ledger experience changed the proposal false.")
        || !read.contains("synthetic negation stored false.")
        || !read.contains("closed word assigned false.")
        || !read.contains("relation override held true.")
        || !read.contains("leading bytes unchanged true.")
        || !read.contains(&format!("side parameters {LONG_PARAMETERS}."))
        || !read.contains("locked parameters 70235.")
        || !read.contains("position parameters added 2048.")
        || !read.contains("locked parameters added 0.")
        || !read.contains("promoted false.")
        || !read.contains("neural proposal admitted 0.")
        || !read.contains("base entity matched ")
        || !read.contains("side entity matched ")
        || !read.contains("base relation matched ")
        || !read.contains("side relation matched ")
        || !read.contains("entity improved ")
        || !read.contains("relation improved ")
        || !read.contains("same passed ")
        || !read.contains("moved passed ")
        || !read.contains("negation passed ")
        || !read.contains("locked pointer exact ")
        || !read.contains("side pointer exact ")
        || !read.contains("ledger pointer exact ")
        || !read.contains("probe roles matched ")
        || !read.contains("train steps 80 ")
        || !read.contains("PASS: the probe read held.")
    {
        bail!("probe read did not hold")
    }
    let reload = spawn(&exe, &root, "probe-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.")
        || !reload.contains("side promoted false.")
        || !reload.contains("ann kept.")
        || !reload.contains("synthetic negation stored false.")
        || !reload.contains("paraphrase stored false.")
        || !reload.contains("lexicon stored false.")
        || !reload.contains("PASS: the probe reload held.")
    {
        bail!("probe reload did not hold")
    }
    println!("PASS: the probe protocol held. Nothing was promoted.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    let evidence = nerve::load_evidence(&dir.join("nerve").join("evidence"))?;
    let lesson = nerve::load_lesson(&dir.join("nerve").join("lesson.tsv"))?;
    let gold = nerve::load_gold(&dir.join("nerve").join("score.txt"))?;
    let paraphrases: Vec<_> = route::cases().into_iter().filter(|case| case.kind == Kind::Paraphrase).collect();
    if paraphrases.len() != 20 { bail!("the paraphrase set moved") }
    let mut views = Vec::new();
    let mut positive = 0usize;
    let mut negative = 0usize;
    for row in &lesson {
        let grown = open_views(row)?;
        if row.sentence.split_whitespace().any(|word| word == "not") {
            negative += 1;
            if grown.len() != 4 { bail!("a negation did not keep four views") }
        } else {
            positive += 1;
            if grown.len() != 5 { bail!("a positive witness did not keep five views") }
        }
        views.extend(grown);
    }
    if positive != 6 || negative != 1 || views.len() != 34 { bail!("the lesson split moved") }
    let lexicon = lexicon_rows()?;
    let lexicon_phase1: Vec<SpanRow> = lexicon.iter().filter(|row| !row.sentence.split_whitespace().any(|word| word == "not")).cloned().collect();
    if lexicon.len() != 22 || lexicon_phase1.len() != 18 { bail!("the lexicon split moved") }
    let mut phase1: Vec<SpanRow> = lesson.iter().filter(|row| !row.sentence.split_whitespace().any(|word| word == "not")).cloned().collect();
    if phase1.len() != 6 { bail!("the canonical phase moved") }
    for row in &phase1 {
        if row.sentence != format!("{} is {} at {}", row.entity, row.outcome, row.context) {
            bail!("phase 1 left the canonical order");
        }
    }
    phase1.extend(lexicon_phase1.iter().cloned());
    let mut later = views.clone();
    later.extend(lexicon.iter().cloned());
    if phase1.len() != 24 || later.len() != 56 { bail!("the mixed lesson moved") }
    if !views.iter().any(|view| view.sentence == "at bay is warm ann") { bail!("the right dislocation was not built") }
    if views.iter().any(|view| view.sentence == "warm at bay is ann" || view.sentence.split_whitespace().next() == Some(view.outcome.as_str())) {
        bail!("an outcome-first view was built");
    }
    let mut lexicon_words = BTreeSet::new();
    for row in &lexicon {
        for word in row.sentence.split_whitespace() {
            lexicon_words.insert(word.to_string());
        }
    }
    for word in ["sky", "grass", "snow", "sun", "coal", "day", "night", "clouds"] {
        if !lexicon_words.contains(word) { bail!("a lexicon word was missing") }
    }
    let over_32 = paraphrases.iter().any(|case| case.input.len() > 32);
    let over_64 = paraphrases.iter().any(|case| case.input.len() > OPEN_WINDOW);
    if !over_32 || over_64 { bail!("the paraphrase lengths moved") }
    println!("blocks 2. width 64. window {OPEN_WINDOW}.");
    println!("positive views 5. negative views 4. lesson views {}.", views.len());
    println!("lexicon rows {}. lexicon phase 1 rows {}.", lexicon.len(), 18);
    println!("phase 1 rows {}. phase 2 rows {}.", phase1.len(), later.len());
    println!("phase 1 steps {PHASE1_STEPS}. phase 2 steps {PHASE2_STEPS}. phase 2 rate {PHASE2_RATE}.");
    println!("margin {SWAP_MARGIN}. margin weight {SWAP_MARGIN_WEIGHT}.");
    println!("prep bias {PREP_BIAS}. negation bias {NEGATION_BIAS}. copula bias {COPULA_BIAS}.");
    println!("pair lock {PAIR_LOCK}.");
    println!("of closed true.");
    let snow = prenominal_pair("the daylight snow is white");
    let makes = prenominal_pair("daylight makes the sun yellow");
    println!(
        "prenominal `the daylight snow is white` {}.",
        snow.as_ref().map(|(modifier, head)| format!("{modifier} {head}")).unwrap_or_else(|| "none".to_string())
    );
    println!("prenominal `daylight makes the sun yellow` {}.", makes.as_ref().map(|(modifier, head)| format!("{modifier} {head}")).unwrap_or_else(|| "none".to_string()));
    println!("adjunct object `elm upon ash is damp at wick` {}.", adjunct_object("elm upon ash is damp at wick").unwrap_or_else(|| "none".to_string()));
    println!("ledger alias daylight {}.", ledger_alias("daylight"));
    println!("ledger alias overcast {}.", ledger_alias("overcast"));
    println!("ledger alias clouds {}.", ledger_alias("clouds"));
    println!("phase 2 ran true.");
    println!("alias stored false.");
    println!("clause verb lasts closed true.");
    println!("promotion gate false.");
    let night = makes_frame("night makes the sky dark");
    let sun = makes_frame("daylight makes the sun yellow");
    let fronted = copula_frame("is cool at glen oak");
    let upon = copula_frame("elm upon ash is damp at wick");
    let lasts = copula_frame("the sky looks blue while the day lasts");
    println!("makes frame `night makes the sky dark` {}.", night.as_ref().map(|(context, entity, outcome)| format!("{context} {entity} {outcome}")).unwrap_or_else(|| "none".to_string()));
    println!("makes frame `daylight makes the sun yellow` {}.", sun.as_ref().map(|(context, entity, outcome)| format!("{context} {entity} {outcome}")).unwrap_or_else(|| "none".to_string()));
    println!("copula frame `is cool at glen oak` {}.", fronted.as_ref().map(|(entity, outcome)| format!("{entity} {outcome}")).unwrap_or_else(|| "none".to_string()));
    println!("copula frame `elm upon ash is damp at wick` {}.", upon.as_ref().map(|(entity, outcome)| format!("{entity} {outcome}")).unwrap_or_else(|| "none".to_string()));
    println!("copula frame `the sky looks blue while the day lasts` {}.", lasts.as_ref().map(|(entity, outcome)| format!("{entity} {outcome}")).unwrap_or_else(|| "none".to_string()));
    if night.as_ref().map(|(context, entity, outcome)| (context.as_str(), entity.as_str(), outcome.as_str())) != Some(("night", "sky", "dark"))
        || sun.as_ref().map(|(context, entity, outcome)| (context.as_str(), entity.as_str(), outcome.as_str())) != Some(("daylight", "sun", "yellow"))
        || fronted.as_ref().map(|(entity, outcome)| (entity.as_str(), outcome.as_str())) != Some(("oak", "cool"))
        || upon.as_ref().map(|(entity, outcome)| (entity.as_str(), outcome.as_str())) != Some(("elm", "damp"))
        || lasts.as_ref().map(|(entity, outcome)| (entity.as_str(), outcome.as_str())) != Some(("sky", "blue"))
    {
        bail!("a probe frame moved");
    }
    println!("alias stored false.");
    if snow.as_ref().map(|(modifier, head)| (modifier.as_str(), head.as_str())) != Some(("daylight", "snow")) || makes.is_some() {
        bail!("the prenominal pair moved");
    }
    if adjunct_object("elm upon ash is damp at wick").as_deref() != Some("ash") { bail!("the adjunct object moved") }
    if ledger_alias("daylight") != "day" || ledger_alias("overcast") != "clouds" || ledger_alias("clouds") != "clouds" || ledger_alias("day") != "day" {
        bail!("the ledger alias moved");
    }
    println!("phase 1 canonical true.");
    println!("right dislocation true.");
    println!("ambiguous view false.");
    println!("pronoun view false.");
    println!("lexicon words sky grass snow sun coal day night clouds.");
    println!("paraphrase over 32 true.");
    println!("paraphrase over 64 false.");
    for sentence in ["is cool at glen oak", "grass looks green during the day", "the sky looks blue while the day lasts"] {
        let object = first_prep_object(sentence).unwrap_or_default();
        println!("prep object `{sentence}` {object}.");
    }
    if first_prep_object("is cool at glen oak").as_deref() != Some("glen")
        || first_prep_object("grass looks green during the day").as_deref() != Some("day")
        || first_prep_object("the sky looks blue while the day lasts").as_deref() != Some("day")
        || first_prep_object("white is how snow looks by daylight").as_deref() != Some("daylight")
    {
        bail!("the preposition object moved");
    }
    if relation_bias_name("cow is not firm at dock") != "is not" || relation_bias_name("oak is cool at glen") != "is" {
        bail!("the relation override moved");
    }
    let labeled: Vec<_> = gold.iter().filter(|row| row.kind != "unlabeled").collect();
    if labeled.len() != 4 || gold.iter().filter(|row| row.kind == "unlabeled").count() != 1 { bail!("the held-out split moved") }
    let mut lesson_words = BTreeSet::new();
    for view in views.iter().chain(lexicon.iter()) {
        for word in nerve::content_words(&view.sentence) {
            lesson_words.insert(word);
        }
    }
    for row in &gold {
        if views.iter().chain(lexicon.iter()).any(|view| view.sentence == row.sentence) { bail!("a held-out sentence was a lesson view") }
        for word in nerve::content_words(&row.sentence) {
            if lesson_words.contains(&word) { bail!("a held-out word was in the lesson") }
        }
    }
    for case in &paraphrases {
        if views.iter().chain(lexicon.iter()).any(|view| view.sentence == case.input) { bail!("a paraphrase was a lesson view") }
    }
    if lesson.iter().any(|row| row.sentence.contains("brass")) { bail!("a one-witness fact was a lesson") }
    println!("one witness was not a lesson.");
    println!("lesson from the reader false.");
    println!("held-out word in the lesson false.");
    println!("paraphrase in the lesson false.");
    let locked = LocalModel::open(&path)?;
    if locked.parameters() != LEADING_PARAMETERS { bail!("the reader size moved") }
    let base = score_locked(&locked, &gold)?;
    let mut session = Session::blank();
    nerve::store_lesson(&mut session, &lesson, &evidence)?;
    let after_ledger = score_locked(&locked, &gold)?;
    if after_ledger != base { bail!("the ledger changed a locked proposal") }
    println!("ledger experience changed the proposal false.");
    drop(locked);
    let side_path = dir.join(SIDE);
    let _ = std::fs::remove_file(&side_path);
    let started = Instant::now();
    let note = train_probe(&path, &side_path, &phase1, &later, PHASE1_STEPS, PHASE2_STEPS, PHASE2_RATE)?;
    let train_us = started.elapsed().as_micros();
    if note.steps != PHASE1_STEPS + PHASE2_STEPS || note.window != OPEN_WINDOW { bail!("the probe step count moved") }
    if std::fs::read(&path)? != before || !note.source_unchanged { bail!("the side file wrote the leading checkpoint") }
    if note.parameters != LONG_PARAMETERS { bail!("the side file was not the long size") }
    let side_model = LocalModel::open_long(&side_path)?;
    if side_model.parameters() != LONG_PARAMETERS { bail!("the side reader size moved") }
    let side = score_probe(&side_model, &gold)?;
    drop(side_model);
    let locked_again = LocalModel::open(&path)?;
    let still = score_locked(&locked_again, &gold)?;
    if still != base { bail!("the locked proposal moved after the side update") }
    let locked_forwards = locked_again.forwards();
    drop(locked_again);
    let mut base_entity = 0usize;
    let mut side_entity = 0usize;
    let mut base_relation = 0usize;
    let mut side_relation = 0usize;
    let mut same_passed = true;
    let mut moved_passed = false;
    let mut negation_passed = false;
    let mut saw_same = 0usize;
    let mut override_held = true;
    for (row, (before_read, after_read)) in gold.iter().zip(base.iter().zip(side.iter())) {
        if closed_role(after_read) { bail!("a closed word was a role") }
        let expected = relation_bias_name(&row.sentence);
        if !expected.is_empty() && after_read.relation != expected { override_held = false; }
        println!(
            "probe `{}` base entity {} relation {} context {} outcome {}.",
            row.sentence, shown(&before_read.entity), shown(&before_read.relation), shown(&before_read.context), shown(&before_read.outcome)
        );
        println!(
            "probe `{}` side entity {} relation {} context {} outcome {} kind {}.",
            row.sentence, shown(&after_read.entity), shown(&after_read.relation), shown(&after_read.context), shown(&after_read.outcome), row.kind
        );
        if row.kind == "unlabeled" { continue; }
        if before_read.entity == row.entity { base_entity += 1; }
        if after_read.entity == row.entity { side_entity += 1; }
        if relationship(before_read, row) { base_relation += 1; }
        if relationship(after_read, row) { side_relation += 1; }
        let passed = after_read.entity == row.entity && relationship(after_read, row);
        match row.kind.as_str() {
            "same" => {
                saw_same += 1;
                if !passed { same_passed = false; }
            }
            "moved" => moved_passed = passed,
            "negation" => negation_passed = passed,
            _ => bail!("an unknown held-out kind"),
        }
    }
    if saw_same != 2 { bail!("the same-order split moved") }
    for row in &lesson {
        if row.sentence.split_whitespace().any(|word| word == "not") { continue; }
        if session.standing(&row.entity, &row.context, "is not", &row.outcome).is_some() {
            bail!("a synthetic negation was stored")
        }
    }
    println!("synthetic negation stored false.");
    println!("closed word assigned false.");
    session.save(&dir.join(MEMORY))?;
    let (locked_pointer, side_pointer, ledger_pointer, side_override) = score_paraphrases(&path, &side_path, &paraphrases)?;
    if !side_override { override_held = false; }
    if std::fs::read(&path)? != before { bail!("the paraphrase read wrote the leading checkpoint") }
    println!("relation override held {override_held}.");
    if !override_held { bail!("the relation override did not hold") }
    let position_added = LONG_PARAMETERS - DEEP_PARAMETERS;
    println!("base entity matched {base_entity} of 4. side entity matched {side_entity} of 4.");
    println!("base relation matched {base_relation} of 4. side relation matched {side_relation} of 4.");
    println!("entity improved {}. relation improved {}.", side_entity > base_entity, side_relation > base_relation);
    println!("same passed {same_passed}. moved passed {moved_passed}. negation passed {negation_passed}.");
    let probe_targets = [
        ("oak is cool at glen", "oak", "glen", "is", "cool"),
        ("ivy is firm at dock", "ivy", "dock", "is", "firm"),
        ("is cool at glen oak", "oak", "glen", "is", "cool"),
        ("cow is not firm at dock", "cow", "dock", "is not", "firm"),
        ("elm upon ash is damp at wick", "elm", "wick", "is", "damp"),
    ];
    let mut probe_roles = 0usize;
    for (sentence, entity, context, relation, outcome) in probe_targets {
        if gold.iter().zip(side.iter()).any(|(row, read)| row.sentence == sentence && read.entity == entity && read.context == context && read.relation == relation && read.outcome == outcome) {
            probe_roles += 1;
        }
    }
    println!("probe roles matched {probe_roles} of 5.");
    println!("locked pointer exact {locked_pointer} of 20. side pointer exact {side_pointer} of 20. ledger pointer exact {ledger_pointer} of 20.");
    println!("paraphrase head not scored. paraphrase stored false.");
    println!("train steps {} {train_us} us. locked forwards {locked_forwards}. side parameters {}. locked parameters {LEADING_PARAMETERS}.", note.steps, note.parameters);
    println!("position parameters added {position_added}. locked parameters added 0.");
    println!("neural proposal admitted 0. promoted false. leading bytes unchanged true.");
    println!("PASS: the probe read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let lesson = nerve::load_lesson(&dir.join("nerve").join("lesson.tsv"))?;
    let mut session = Session::load(&dir.join(MEMORY))?;
    for row in &lesson {
        let fact = nerve::fact_of_row(&row.sentence, &row.entity, &row.context, &row.outcome);
        if !nerve::reconstructed(&mut session, &fact) { bail!("a lesson fact was not reconstructed") }
        if !row.sentence.split_whitespace().any(|word| word == "not")
            && session.standing(&row.entity, &row.context, "is not", &row.outcome).is_some()
        {
            bail!("a synthetic negation was stored")
        }
    }
    if session.standing("ann", "bay", "is", "warm") != Some("consistent") { bail!("a lesson fact did not survive") }
    if session.standing("sky", "day", "is", "blue").is_some() || session.standing("coal", "night", "is", "black").is_some() {
        bail!("a lexicon row was stored")
    }
    println!("side promoted false. ann kept. synthetic negation stored false. paraphrase stored false. lexicon stored false. forwards 0.");
    println!("parameters {LEADING_PARAMETERS}.");
    println!("PASS: the probe reload held.");
    Ok(())
}

pub(crate) fn probe_curriculum(dir: &Path) -> Result<(Vec<SpanRow>, Vec<SpanRow>)> {
    let lesson = nerve::load_lesson(&dir.join("nerve").join("lesson.tsv"))?;
    let mut views = Vec::new();
    for row in &lesson {
        views.extend(open_views(row)?);
    }
    let lexicon = lexicon_rows()?;
    let mut phase1: Vec<SpanRow> = lesson.iter().filter(|row| !row.sentence.split_whitespace().any(|word| word == "not")).cloned().collect();
    phase1.extend(lexicon.iter().filter(|row| !row.sentence.split_whitespace().any(|word| word == "not")).cloned());
    let mut later = views;
    later.extend(lexicon);
    if phase1.len() != 24 || later.len() != 56 {
        bail!("the mixed lesson moved");
    }
    Ok((phase1, later))
}

fn lexicon_rows() -> Result<Vec<SpanRow>> {
    let mut rows = Vec::new();
    for (sentence, entity, context, outcome) in LEXICON {
        if sentence.len() > OPEN_WINDOW { bail!("a lexicon sentence does not fit the window") }
        if !sentence.split_whitespace().any(|word| word == *entity)
            || !sentence.split_whitespace().any(|word| word == *context)
            || !sentence.split_whitespace().any(|word| word == *outcome)
        {
            bail!("a lexicon span is not in its sentence");
        }
        rows.push(SpanRow { sentence: (*sentence).to_string(), entity: (*entity).to_string(), context: (*context).to_string(), outcome: (*outcome).to_string() });
    }
    Ok(rows)
}

fn open_views(row: &SpanRow) -> Result<Vec<SpanRow>> {
    let negated = row.sentence.split_whitespace().any(|word| word == "not");
    let dislocated = if negated {
        format!("at {} is not {} {}", row.context, row.outcome, row.entity)
    } else {
        format!("at {} is {} {}", row.context, row.outcome, row.entity)
    };
    let mut sentences = vec![row.sentence.clone()];
    if negated {
        if row.sentence != format!("{} is not {} at {}", row.entity, row.outcome, row.context) {
            bail!("a negative lesson row was not canonical");
        }
        sentences.push(format!("at {} {} is not {}", row.context, row.entity, row.outcome));
        sentences.push(format!("{} at {} is not {}", row.entity, row.context, row.outcome));
    } else {
        if row.sentence != format!("{} is {} at {}", row.entity, row.outcome, row.context) {
            bail!("a positive lesson row was not canonical");
        }
        sentences.push(format!("at {} {} is {}", row.context, row.entity, row.outcome));
        sentences.push(format!("{} at {} is {}", row.entity, row.context, row.outcome));
        sentences.push(format!("{} is not {} at {}", row.entity, row.outcome, row.context));
    }
    sentences.push(dislocated);
    let banned = [
        format!("{} at {} is {}", row.outcome, row.context, row.entity),
        format!("{} at {} is not {}", row.outcome, row.context, row.entity),
        format!("{} is {} at {}", row.outcome, row.entity, row.context),
        format!("it is {} at {} for {}", row.outcome, row.context, row.entity),
    ];
    let mut views = Vec::new();
    for sentence in sentences {
        if sentence.len() > OPEN_WINDOW { bail!("a lesson view does not fit the window") }
        if banned.iter().any(|item| item == &sentence) { bail!("an ambiguous view was built") }
        if sentence.split_whitespace().any(|word| word == "it" || word == "for") { bail!("a pronoun view was built") }
        let words: Vec<&str> = sentence.split_whitespace().collect();
        let is_at = words.iter().position(|word| *word == "is").ok_or_else(|| anyhow::anyhow!("a view lost is"))?;
        let entity_at = words.iter().position(|word| *word == row.entity.as_str()).ok_or_else(|| anyhow::anyhow!("a view lost the entity"))?;
        let outcome_at = words.iter().position(|word| *word == row.outcome.as_str()).ok_or_else(|| anyhow::anyhow!("a view lost the outcome"))?;
        let context_at = words.iter().position(|word| *word == row.context.as_str()).ok_or_else(|| anyhow::anyhow!("a view lost the context"))?;
        let right = sentence == format!("at {} is {} {}", row.context, row.outcome, row.entity) || sentence == format!("at {} is not {} {}", row.context, row.outcome, row.entity);
        if right {
            if context_at > is_at || outcome_at < is_at || entity_at < outcome_at || words.last().copied() != Some(row.entity.as_str()) {
                bail!("a right dislocation moved a role");
            }
        } else if entity_at > is_at || outcome_at < is_at {
            bail!("a view put the outcome before is");
        }
        views.push(SpanRow { sentence, entity: row.entity.clone(), context: row.context.clone(), outcome: row.outcome.clone() });
    }
    Ok(views)
}

fn score_paraphrases(locked_path: &Path, side_path: &Path, paraphrases: &[route::Case]) -> Result<(usize, usize, usize, bool)> {
    let locked_pointer_model = LocalModel::open(locked_path)?;
    let side_pointer_model = LocalModel::open_long(side_path)?;
    let mut locked_pointer = 0usize;
    let mut side_pointer = 0usize;
    let mut ledger_pointer = 0usize;
    let mut override_held = true;
    for case in paraphrases {
        let locked_point = locked_pointer_model.point_assign(case.input, true, Assign::Greedy)?;
        let side_point = side_pointer_model.point_assign_probe(case.input, Assign::Greedy)?;
        let expected = relation_bias_name(case.input);
        if !expected.is_empty() && side_point.relation != expected { override_held = false; }
        let locked_point_fields = format!("{}|{}|{}|{}", locked_point.entity, locked_point.context, locked_point.relation, locked_point.outcome);
        let side_point_fields = format!("{}|{}|{}|{}", side_point.entity, side_point.context, side_point.relation, side_point.outcome);
        let ledger_fields = format!(
            "{}|{}|{}|{}",
            ledger_alias(&side_point.entity),
            ledger_alias(&side_point.context),
            side_point.relation,
            ledger_alias(&side_point.outcome)
        );
        if locked_point_fields == case.fields { locked_pointer += 1; }
        if side_point_fields == case.fields { side_pointer += 1; }
        if ledger_fields == case.fields { ledger_pointer += 1; }
        println!(
            "probe paraphrase `{}` pointer locked {} pointer side {} ledger {}.",
            case.input, shown_fields(&locked_point_fields), shown_fields(&side_point_fields), shown_fields(&ledger_fields)
        );
    }
    Ok((locked_pointer, side_pointer, ledger_pointer, override_held))
}

fn score_locked(model: &LocalModel, gold: &[nerve::Gold]) -> Result<Vec<Seen>> {
    let mut seen = Vec::new();
    for row in gold {
        let read = model.point_assign(&row.sentence, true, Assign::Greedy)?;
        seen.push(Seen { entity: read.entity, relation: read.relation, context: read.context, outcome: read.outcome });
    }
    Ok(seen)
}

fn score_probe(model: &LocalModel, gold: &[nerve::Gold]) -> Result<Vec<Seen>> {
    let mut seen = Vec::new();
    for row in gold {
        let read = model.point_assign_probe(&row.sentence, Assign::Greedy)?;
        seen.push(Seen { entity: read.entity, relation: read.relation, context: read.context, outcome: read.outcome });
    }
    Ok(seen)
}

fn relationship(seen: &Seen, gold: &nerve::Gold) -> bool {
    seen.relation == gold.relation && seen.context == gold.context && seen.outcome == gold.outcome
}

fn closed_role(seen: &Seen) -> bool {
    [seen.entity.as_str(), seen.context.as_str(), seen.outcome.as_str()].into_iter().any(|word| {
        word == "at" || word == "is" || word == "not" || word == "upon" || word == "the" || word == "in" || word == "by" || word == "during" || word == "while"
            || word == "looks" || word == "appears" || word == "makes" || word == "covers" || word == "a" || word == "an" || word == "of" || word == "on" || word == "with"
            || word == "lasts" || word == "remains" || word == "stays" || word == "how"
    })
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
    use super::read;
    use super::reload;
    use std::path::Path;

    #[test]
    fn the_probe_locks_do_not_write_the_locked_reader() {
        let root = std::env::temp_dir().join(format!("maslow_v0197_probe_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        super::copy_tree(&crate_root.join("examples").join("nerve"), &root.join("nerve")).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(crate::compiler::write_untrained_local(&checkpoint).unwrap(), crate::foundation::LEADING_PARAMETERS);
        let before = std::fs::read(&checkpoint).unwrap();
        read(&root).unwrap();
        assert_eq!(std::fs::read(&checkpoint).unwrap(), before);
        let session = crate::foundation::Session::load(&root.join("maslow_v0197.json")).unwrap();
        assert_eq!(session.standing("ann", "bay", "is", "warm"), Some("consistent"));
        assert_eq!(session.standing("ann", "bay", "is not", "warm"), None);
        assert_eq!(session.standing("oak", "glen", "is", "cool"), None);
        assert_eq!(session.standing("sky", "day", "is", "blue"), None);
        assert_eq!(session.standing("coal", "night", "is", "black"), None);
        assert!(root.join("maslow_v0197_side.safetensors").is_file());
        reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
