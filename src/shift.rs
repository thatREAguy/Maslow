//! v0.9.12.4 shifted objective.
//! Continues the accepted contrast checkpoint. It does not train a new reader.
//! A field already at its baseline ceiling is not an objective.
//! Authority requires the remaining fields to rise and every field to hold.
//! A gain that drops one field is kept as a lesson and is not authority.
//! Fresh wording and the regression set do not choose. No fact is stored.

use super::reader::{bind, ordinary};
use super::super::{label_ids, Ctx, Entity, Ir, Op, TypedTransformer, Value, BATCH, LEARNING_RATE, ROLE_PARAMS};
use crate::gate::{ExtremeOutcome, MaslowGate};
use anyhow::Result;
use candle_core::Device;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

const SEEDS: [u64; 4] = [0x0091_0001, 0x0091_0002, 0x0091_0003, 0x0091_0004];
const STEP_CAP: u32 = 120;
const PATIENCE: u32 = 40;
const VAL_EVERY: u32 = 10;
const LAMBDA: f64 = 0.5;
const TASK: &str = "reader_training";
const CORPUS: &str = "reader_v09124";
const STRATEGY: &str = "local-0.50-shift";
const PRIOR: &str = "maslow_v09122_reader.safetensors";
const CHECKPOINT: &str = "maslow_v09124_reader.safetensors";
const LESSON: &str = "maslow_v09124_lesson.safetensors";
const GATE_FILE: &str = "maslow_v09124_gate.json";
const LIVE_MISS: &str = "coal appears not black by sunset";
const WATCHED: [&str; 9] = [
    "maslow_v0911_reader.safetensors",
    "maslow_v0911_gate.json",
    "maslow_v0912_reader.safetensors",
    "maslow_v0912_gate.json",
    "maslow_v09121_reader.safetensors",
    "maslow_v09121_gate.json",
    PRIOR,
    "maslow_v09122_gate.json",
    "maslow_v095_facts.json",
];

#[derive(Clone, Copy, PartialEq, Debug)]
enum Keep {
    Candidate,
    Lesson,
    Pass,
}

#[derive(Clone)]
struct Sample {
    sentence: String,
    target: [u32; 5],
    spans: [(usize, usize); 3],
    cues: Vec<(usize, usize)>,
    op: u32,
}

struct Corpus {
    questions: Vec<Sample>,
    pairs: Vec<(Sample, Sample)>,
    rehearsal: Vec<Sample>,
    val: Vec<Sample>,
    fresh: Vec<Sample>,
    regression: Vec<Sample>,
    omitted: usize,
}

#[derive(Clone, Copy, Serialize)]
struct Fields {
    complete: u32,
    total: u32,
    op: u32,
    entity: u32,
    context: u32,
    value: u32,
    query_op: u32,
    query_n: u32,
    assert_op: u32,
    assert_n: u32,
    negate_op: u32,
    negate_n: u32,
}

#[derive(Clone, Serialize)]
struct CueCount {
    cue: String,
    correct: u32,
    total: u32,
}

struct Measured {
    val: Fields,
    fresh: Fields,
    regression: Fields,
    live: [u32; 5],
    val_cues: Vec<CueCount>,
    fresh_cues: Vec<CueCount>,
    regression_cues: Vec<CueCount>,
}

struct SeedRun {
    seed: u64,
    steps: u32,
    best_objective: u32,
    saved: bool,
    lesson_net: u32,
    lesson_saved: bool,
    elapsed_ms: u64,
    path: PathBuf,
    lesson_path: PathBuf,
    fault: Option<String>,
}

#[derive(Serialize)]
struct Report {
    protocol_ok: bool,
    parameters: usize,
    representation: &'static str,
    prior_replaced: bool,
    candidate_committed: bool,
    scored_from: &'static str,
    objective: String,
    baseline_objective: u32,
    scored_objective: u32,
    baseline_validation: Fields,
    checkpoint_validation: Fields,
    checkpoint_fresh: Fields,
    checkpoint_regression: Fields,
    baseline_question_cues: Vec<CueCount>,
    scored_question_cues: Vec<CueCount>,
    fresh_question_cues: Vec<CueCount>,
    regression_question_cues: Vec<CueCount>,
    lesson_preserved: bool,
    lesson_authority: bool,
    lesson_validation: Fields,
    guards_held: bool,
    objective_improved: bool,
    live_sentence: &'static str,
    live_target: [u32; 5],
    live_predicted: [u32; 5],
    fresh_chose_the_seed: bool,
    regression_chose_the_seed: bool,
    omitted_over_32: usize,
    facts_stored: u64,
}

pub fn run(dir: &Path) -> Result<()> {
    run_capped(dir, STEP_CAP, &SEEDS)
}

fn run_capped(dir: &Path, step_cap: u32, seeds: &[u64]) -> Result<()> {
    let corpus = corpus();
    let prior = dir.join(PRIOR);
    if !prior.is_file() {
        anyhow::bail!("REFUSE: {PRIOR} is not here. shift continues that contrast checkpoint and does not train a new reader.");
    }
    let before = watched(dir);
    let mut gate = MaslowGate::with_learning_steps(50_000, step_cap as u64 * seeds.len() as u64);
    let experience = dir.join(GATE_FILE);
    if experience.is_file() {
        gate.load_experience(&experience)?;
    }
    gate.learning_decision(step_cap as u64 * seeds.len() as u64, STRATEGY, CORPUS)?;
    let started = Instant::now();
    let prior_model = open_local(&prior)?;
    let baseline_measured = measure(&prior_model, &corpus)?;
    drop(prior_model);
    let baseline = baseline_measured.val;
    let baseline_objective = objective(&baseline, &baseline);
    let mut runs = Vec::with_capacity(seeds.len());
    for seed in seeds {
        match train_seed(dir, &corpus, &prior, *seed, step_cap, baseline) {
            Ok(run) => {
                let faulted = run.fault.is_some();
                runs.push(run);
                if faulted {
                    break;
                }
            }
            Err(error) => {
                runs.push(SeedRun {
                    seed: *seed,
                    steps: 0,
                    best_objective: baseline_objective,
                    saved: false,
                    lesson_net: field_sum(&baseline),
                    lesson_saved: false,
                    elapsed_ms: 0,
                    path: dir.join(format!("maslow_v09124_{seed:08x}.safetensors")),
                    lesson_path: dir.join(format!("maslow_v09124_{seed:08x}_lesson.safetensors")),
                    fault: Some(error.to_string()),
                });
                break;
            }
        }
    }
    if runs.is_empty() {
        anyhow::bail!("the shifted lesson did not start");
    }
    let chosen = runs
        .iter()
        .filter(|run| run.saved && run.fault.is_none())
        .max_by_key(|run| (run.best_objective, std::cmp::Reverse(run.seed)));
    let lesson_choice = runs
        .iter()
        .filter(|run| run.lesson_saved && run.fault.is_none())
        .max_by_key(|run| (run.lesson_net, std::cmp::Reverse(run.seed)));
    let (scored, scored_from) = match chosen {
        Some(run) => match open_local(&run.path) {
            Ok(model) => (measure(&model, &corpus)?, "candidate"),
            Err(_) => (measure_path(&prior, &corpus)?, "prior"),
        },
        None => (measure_path(&prior, &corpus)?, "prior"),
    };
    let guards_held = guards_hold(&scored.val, &baseline);
    let scored_objective = objective(&scored.val, &baseline);
    let objective_improved = scored_objective > baseline_objective && scored_from == "candidate";
    let improved = objective_improved && guards_held && chosen.is_some();
    let steps_used: u64 = runs.iter().map(|run| run.steps as u64).sum();
    let live_target = corpus
        .regression
        .iter()
        .find(|row| row.sentence == LIVE_MISS)
        .map(|row| row.target)
        .unwrap_or([9, 9, 9, 9, 9]);
    let rate = |count: u32, total: u32| if total == 0 { 0.0 } else { count as f64 / total as f64 };
    let objective_total = objective_total(&baseline);
    let lesson_file = dir.join(LESSON);
    let lesson_copied = match lesson_choice {
        Some(run) => match std::fs::copy(&run.lesson_path, &lesson_file) {
            Ok(_) => true,
            Err(error) => {
                let mut failed = failure_shell();
                failed.learning_steps_used = steps_used;
                failed.note = Some(format!("lesson copy failed: {error}"));
                gate.record_failed_reader(&experience, failed)?;
                return Err(error.into());
            }
        },
        None => {
            let _ = std::fs::remove_file(&lesson_file);
            false
        }
    };
    let lesson_validation = if lesson_copied {
        match open_local(&lesson_file) {
            Ok(model) => score(&model, &corpus.val)?,
            Err(_) => {
                let _ = std::fs::remove_file(&lesson_file);
                Fields::empty()
            }
        }
    } else {
        Fields::empty()
    };
    let lesson_preserved = lesson_validation.total > 0;
    let label = objective_label(&baseline);
    let mut outcome = ExtremeOutcome {
        task_type: TASK.into(),
        corpus_id: CORPUS.into(),
        strategy: STRATEGY.into(),
        success: improved,
        initial_loss: None,
        final_loss: None,
        held_out_accuracy: Some(rate(scored.regression.query_op, scored.regression.query_n)),
        validation_loss_before: None,
        validation_loss_after: None,
        accuracy_before: Some(rate(baseline_objective, objective_total)),
        accuracy_after: Some(rate(scored_objective, objective_total)),
        improvement_per_step: None,
        validation_predictions: Some(corpus.val.len() as u64),
        elapsed_ms: started.elapsed().as_millis() as u64,
        inference_credits_used: 0,
        learning_steps_used: steps_used,
        checkpoint_id: None,
        note: Some(format!(
            "objective {label} {baseline_objective}/{objective_total} -> {scored_objective}/{objective_total}; query {}/{} -> {}/{}; assert {}/{} -> {}/{}; negate {}/{} -> {}/{}; entity {} -> {}; context {} -> {}; value {} -> {}",
            baseline.query_op,
            baseline.query_n,
            scored.val.query_op,
            scored.val.query_n,
            baseline.assert_op,
            baseline.assert_n,
            scored.val.assert_op,
            scored.val.assert_n,
            baseline.negate_op,
            baseline.negate_n,
            scored.val.negate_op,
            scored.val.negate_n,
            baseline.entity,
            scored.val.entity,
            baseline.context,
            scored.val.context,
            baseline.value,
            scored.val.value
        )),
        train_accuracy_before: None,
        train_accuracy_after: None,
    };
    let checkpoint = dir.join(CHECKPOINT);
    let committed = if improved {
        let path = &chosen.unwrap().path;
        let attempt = dir.join("maslow_v09124_reader.attempt.safetensors");
        let _ = std::fs::copy(path, &attempt);
        match gate.commit_acquired(path, &checkpoint, &experience, outcome) {
            Ok(()) => {
                gate.spend_learning_steps(steps_used)?;
                let _ = std::fs::remove_file(&attempt);
                true
            }
            Err(error) => {
                let mut failed = failure_shell();
                failed.learning_steps_used = steps_used;
                failed.note = Some(format!("commit failed: {error}"));
                failed.accuracy_before = Some(rate(baseline_objective, objective_total));
                failed.accuracy_after = Some(rate(scored_objective, objective_total));
                gate.record_failed_reader(&experience, failed)?;
                return Err(error);
            }
        }
    } else {
        outcome.success = false;
        outcome.checkpoint_id = None;
        gate.record_failed_reader(&experience, outcome)?;
        false
    };
    for run in &runs {
        if run.path != checkpoint {
            let _ = std::fs::remove_file(&run.path);
        }
        if run.lesson_path != lesson_file {
            let _ = std::fs::remove_file(&run.lesson_path);
        }
    }
    let after = watched(dir);
    let lesson_authority = false;
    let protocol_ok = corpus_holds(&corpus)
        && model_is_local()
        && before == after
        && !dir.join("maslow_v09124_facts.json").exists()
        && lesson_file != checkpoint
        && !lesson_authority
        && (!lesson_preserved || lesson_file.is_file())
        && (!committed || (objective_improved && guards_held));
    let report = Report {
        protocol_ok,
        parameters: ROLE_PARAMS,
        representation: "local",
        prior_replaced: before[6] != after[6],
        candidate_committed: committed,
        scored_from,
        objective: label.clone(),
        baseline_objective,
        scored_objective,
        baseline_validation: baseline,
        checkpoint_validation: scored.val,
        checkpoint_fresh: scored.fresh,
        checkpoint_regression: scored.regression,
        baseline_question_cues: baseline_measured.val_cues.clone(),
        scored_question_cues: scored.val_cues.clone(),
        fresh_question_cues: scored.fresh_cues.clone(),
        regression_question_cues: scored.regression_cues.clone(),
        lesson_preserved,
        lesson_authority,
        lesson_validation,
        guards_held,
        objective_improved: committed && objective_improved,
        live_sentence: LIVE_MISS,
        live_target,
        live_predicted: scored.live,
        fresh_chose_the_seed: false,
        regression_chose_the_seed: false,
        omitted_over_32: corpus.omitted,
        facts_stored: 0,
    };
    std::fs::write(dir.join("maslow_v09124_experience.json"), serde_json::to_string_pretty(&report)?)?;
    println!("=== SHIFT v0.9.12.4 ===");
    println!("Parameters {ROLE_PARAMS}. Continued the contrast checkpoint. A full field is not an objective. A dropped field is kept for learning and is not authority.");
    println!("Validation uses more than one question cue. Authority requires the open fields to rise and every field to hold. Fresh wording and the regression set do not choose.");
    println!(
        "Objective {label}. Baseline {baseline_objective}/{objective_total}. Questions {}. Rehearsal pairs {}. Unpaired asserts {}. Validation {}. Fresh {}. Regression {}. Omitted {}.",
        corpus.questions.len(),
        corpus.pairs.len(),
        corpus.rehearsal.len(),
        corpus.val.len(),
        corpus.fresh.len(),
        corpus.regression.len(),
        corpus.omitted
    );
    for run in &runs {
        let authority = if run.saved { format!("objective {}", run.best_objective) } else { "none".to_string() };
        let lesson = if run.lesson_saved { format!("net {}", run.lesson_net) } else { "none".to_string() };
        println!("  seed {:08x} steps {} authority {authority} lesson {lesson} elapsed {}ms", run.seed, run.steps, run.elapsed_ms);
    }
    print_fields("baseline validation", &baseline);
    print_cues("baseline questions", &baseline_measured.val_cues);
    print_fields("scored validation", &scored.val);
    print_cues("scored questions", &scored.val_cues);
    print_fields("scored fresh", &scored.fresh);
    print_cues("fresh questions", &scored.fresh_cues);
    print_fields("scored regression", &scored.regression);
    print_cues("regression questions", &scored.regression_cues);
    if lesson_preserved {
        print_fields("lesson validation", &lesson_validation);
    }
    println!(
        "Scored from {scored_from}. Candidate committed: {committed}. Guards held: {guards_held}. Objective improved: {}. Lesson preserved: {lesson_preserved}. Lesson authority: {lesson_authority}.",
        committed && objective_improved
    );
    println!("  {LIVE_MISS}");
    println!("  predicted {:?} target {live_target:?}", scored.live);
    println!("The v0.9.11 reader, the v0.9.12 candidate, the v0.9.12.1 checkpoint, and the v0.9.12.2 checkpoint were not replaced. No fact was stored.");
    if protocol_ok {
        println!("PASS: the shift protocol held. A score is not a promotion.");
        println!("The v0.9.11 reader stays in service. This is not a 99.4% result.");
        Ok(())
    } else {
        println!("FAIL: the shift protocol did not hold.");
        anyhow::bail!("shift protocol")
    }
}

fn measure_path(path: &Path, corpus: &Corpus) -> Result<Measured> {
    let model = open_local(path)?;
    measure(&model, corpus)
}

fn measure(model: &TypedTransformer, corpus: &Corpus) -> Result<Measured> {
    Ok(Measured {
        val: score(model, &corpus.val)?,
        fresh: score(model, &corpus.fresh)?,
        regression: score(model, &corpus.regression)?,
        live: predict_one(model, LIVE_MISS)?,
        val_cues: question_cues(model, &corpus.val)?,
        fresh_cues: question_cues(model, &corpus.fresh)?,
        regression_cues: question_cues(model, &corpus.regression)?,
    })
}

fn print_fields(name: &str, fields: &Fields) {
    println!(
        "  {name} {}/{} op {}/{} query {}/{} assert {}/{} negate {}/{} entity {}/{} context {}/{} value {}/{}",
        fields.complete,
        fields.total,
        fields.op,
        fields.total,
        fields.query_op,
        fields.query_n,
        fields.assert_op,
        fields.assert_n,
        fields.negate_op,
        fields.negate_n,
        fields.entity,
        fields.total,
        fields.context,
        fields.total,
        fields.value,
        fields.total
    );
}

fn print_cues(name: &str, cues: &[CueCount]) {
    if cues.is_empty() {
        return;
    }
    let text = cues.iter().map(|cue| format!("{} {}/{}", cue.cue, cue.correct, cue.total)).collect::<Vec<_>>().join(" ");
    println!("  {name}: {text}");
}

fn failure_shell() -> ExtremeOutcome {
    ExtremeOutcome {
        task_type: TASK.into(),
        corpus_id: CORPUS.into(),
        strategy: STRATEGY.into(),
        success: false,
        initial_loss: None,
        final_loss: None,
        held_out_accuracy: None,
        validation_loss_before: None,
        validation_loss_after: None,
        accuracy_before: None,
        accuracy_after: None,
        improvement_per_step: None,
        validation_predictions: None,
        elapsed_ms: 0,
        inference_credits_used: 0,
        learning_steps_used: 0,
        checkpoint_id: None,
        note: None,
        train_accuracy_before: None,
        train_accuracy_after: None,
    }
}

fn field_sum(fields: &Fields) -> u32 {
    fields.query_op + fields.assert_op + fields.negate_op + fields.entity + fields.context + fields.value
}

fn objective(now: &Fields, baseline: &Fields) -> u32 {
    let mut sum = 0u32;
    for (value, base, total) in [
        (now.query_op, baseline.query_op, baseline.query_n),
        (now.assert_op, baseline.assert_op, baseline.assert_n),
        (now.negate_op, baseline.negate_op, baseline.negate_n),
        (now.entity, baseline.entity, baseline.total),
        (now.context, baseline.context, baseline.total),
        (now.value, baseline.value, baseline.total),
    ] {
        if total > 0 && base < total {
            sum += value;
        }
    }
    sum
}

fn objective_total(baseline: &Fields) -> u32 {
    let mut sum = 0u32;
    for (base, total) in [
        (baseline.query_op, baseline.query_n),
        (baseline.assert_op, baseline.assert_n),
        (baseline.negate_op, baseline.negate_n),
        (baseline.entity, baseline.total),
        (baseline.context, baseline.total),
        (baseline.value, baseline.total),
    ] {
        if total > 0 && base < total {
            sum += total;
        }
    }
    sum
}

fn objective_label(baseline: &Fields) -> String {
    let mut names = Vec::new();
    if baseline.query_n > 0 && baseline.query_op < baseline.query_n {
        names.push("query");
    }
    if baseline.assert_n > 0 && baseline.assert_op < baseline.assert_n {
        names.push("assert");
    }
    if baseline.negate_n > 0 && baseline.negate_op < baseline.negate_n {
        names.push("negate");
    }
    if baseline.total > 0 && baseline.entity < baseline.total {
        names.push("entity");
    }
    if baseline.total > 0 && baseline.context < baseline.total {
        names.push("context");
    }
    if baseline.total > 0 && baseline.value < baseline.total {
        names.push("value");
    }
    if names.is_empty() { "none".to_string() } else { names.join("+") }
}

fn guards_hold(now: &Fields, baseline: &Fields) -> bool {
    now.query_op >= baseline.query_op
        && now.assert_op >= baseline.assert_op
        && now.negate_op >= baseline.negate_op
        && now.entity >= baseline.entity
        && now.context >= baseline.context
        && now.value >= baseline.value
}

fn keep_weights(now: &Fields, baseline: &Fields, best_objective: u32, best_net: u32) -> Keep {
    let guards = guards_hold(now, baseline);
    if objective(now, baseline) > best_objective && guards {
        Keep::Candidate
    } else if field_sum(now) > best_net && !guards {
        Keep::Lesson
    } else {
        Keep::Pass
    }
}

fn train_seed(dir: &Path, corpus: &Corpus, prior: &Path, seed: u64, step_cap: u32, baseline: Fields) -> Result<SeedRun> {
    let mut model = open_local(prior)?;
    if corpus.questions.is_empty() || corpus.pairs.is_empty() {
        anyhow::bail!("the shifted lesson has no questions or no rehearsal pairs");
    }
    let mut question_order: Vec<usize> = (0..corpus.questions.len()).collect();
    let mut pair_order: Vec<usize> = (0..corpus.pairs.len()).collect();
    let mut rng = StdRng::seed_from_u64(seed);
    question_order.shuffle(&mut rng);
    pair_order.shuffle(&mut rng);
    let mut question_cursor = 0usize;
    let mut pair_cursor = 0usize;
    let mut rehearsal_cursor = 0usize;
    let mut opt = model.optimizer(LEARNING_RATE)?;
    let path = dir.join(format!("maslow_v09124_{seed:08x}.safetensors"));
    let lesson_path = dir.join(format!("maslow_v09124_{seed:08x}_lesson.safetensors"));
    let mut steps = 0u32;
    let mut since_best = 0u32;
    let mut best_objective = objective(&baseline, &baseline);
    let mut best_seen = best_objective;
    let mut best_net = field_sum(&baseline);
    let mut saved = false;
    let mut lesson_saved = false;
    let mut lesson_net = best_net;
    let mut fault = None;
    let started = Instant::now();
    let label = objective_label(&baseline);
    while steps < step_cap {
        let mut sentences = Vec::with_capacity(BATCH);
        let mut targets = Vec::with_capacity(BATCH);
        let mut spans = Vec::with_capacity(BATCH);
        let mut cues = Vec::with_capacity(BATCH);
        let pair = &corpus.pairs[pair_order[pair_cursor % pair_order.len()]];
        pair_cursor += 1;
        for sample in [&pair.0, &pair.1] {
            push_sample(&mut sentences, &mut targets, &mut spans, &mut cues, sample);
        }
        if !corpus.rehearsal.is_empty() {
            let sample = &corpus.rehearsal[rehearsal_cursor % corpus.rehearsal.len()];
            rehearsal_cursor += 1;
            push_sample(&mut sentences, &mut targets, &mut spans, &mut cues, sample);
        }
        while sentences.len() < BATCH {
            let sample = &corpus.questions[question_order[question_cursor % question_order.len()]];
            question_cursor += 1;
            push_sample(&mut sentences, &mut targets, &mut spans, &mut cues, sample);
        }
        let loss = match model.loss_operation(&sentences, &targets, &spans, &cues, LAMBDA) {
            Ok(loss) => loss,
            Err(error) => {
                steps += 1;
                fault = Some(error.to_string());
                break;
            }
        };
        if let Err(error) = model.backward(&loss, &mut opt) {
            steps += 1;
            fault = Some(error.to_string());
            break;
        }
        steps += 1;
        if steps % VAL_EVERY != 0 && steps != step_cap {
            continue;
        }
        let fields = match score(&model, &corpus.val) {
            Ok(fields) => fields,
            Err(error) => {
                fault = Some(error.to_string());
                break;
            }
        };
        let seen = objective(&fields, &baseline);
        let decision = keep_weights(&fields, &baseline, best_objective, best_net);
        if seen > best_seen {
            best_seen = seen;
            since_best = 0;
        } else {
            since_best += VAL_EVERY;
        }
        match decision {
            Keep::Candidate => {
                best_objective = seen;
                saved = true;
                if let Err(error) = model.save_weights(&path) {
                    fault = Some(error.to_string());
                    saved = false;
                    break;
                }
            }
            Keep::Lesson => {
                lesson_net = field_sum(&fields);
                best_net = lesson_net;
                lesson_saved = true;
                if let Err(error) = model.save_weights(&lesson_path) {
                    fault = Some(error.to_string());
                    lesson_saved = false;
                    break;
                }
            }
            Keep::Pass => {}
        }
        if steps % 20 == 0 || steps == step_cap {
            let mark = match decision {
                Keep::Candidate => "authority",
                Keep::Lesson => "lesson",
                Keep::Pass => "pass",
            };
            println!(
                "  seed {seed:08x} step {steps}: objective {seen} {label} query {}/{} assert {}/{} negate {}/{} entity {} context {} value {} {mark}",
                fields.query_op, fields.query_n, fields.assert_op, fields.assert_n, fields.negate_op, fields.negate_n, fields.entity, fields.context, fields.value
            );
        }
        if since_best >= PATIENCE {
            break;
        }
    }
    Ok(SeedRun {
        seed,
        steps,
        best_objective,
        saved,
        lesson_net,
        lesson_saved,
        elapsed_ms: started.elapsed().as_millis() as u64,
        path,
        lesson_path,
        fault,
    })
}

fn push_sample<'a>(
    sentences: &mut Vec<&'a str>,
    targets: &mut Vec<[u32; 5]>,
    spans: &mut Vec<[(usize, usize); 3]>,
    cues: &mut Vec<Vec<(usize, usize)>>,
    sample: &'a Sample,
) {
    sentences.push(sample.sentence.as_str());
    targets.push(sample.target);
    spans.push(sample.spans);
    cues.push(sample.cues.clone());
}

fn open_local(path: &Path) -> Result<TypedTransformer> {
    let mut model = TypedTransformer::with_local(&Device::Cpu)?;
    model.load_weights(path).map_err(|error| anyhow::anyhow!("{error}"))?;
    if !model.local_store || model.op_local || model.word_store || model.parameter_count() != ROLE_PARAMS {
        anyhow::bail!("restored reader is not the local configuration");
    }
    Ok(model)
}

fn score(model: &TypedTransformer, rows: &[Sample]) -> Result<Fields> {
    if rows.is_empty() {
        return Ok(Fields::empty());
    }
    let sentences: Vec<&str> = rows.iter().map(|row| row.sentence.as_str()).collect();
    let preds = model.classify(&sentences).map_err(|error| anyhow::anyhow!("{error}"))?;
    let mut scored = Fields::empty();
    scored.total = rows.len() as u32;
    for row in rows {
        match row.op {
            0 => scored.assert_n += 1,
            1 => scored.query_n += 1,
            2 => scored.negate_n += 1,
            _ => {}
        }
    }
    for (row, pred) in rows.iter().zip(preds) {
        if pred == row.target {
            scored.complete += 1;
        }
        if pred[0] == row.target[0] {
            scored.op += 1;
            match row.op {
                0 => scored.assert_op += 1,
                1 => scored.query_op += 1,
                2 => scored.negate_op += 1,
                _ => {}
            }
        }
        if pred[1] == row.target[1] {
            scored.entity += 1;
        }
        if pred[3] == row.target[3] {
            scored.context += 1;
        }
        if pred[4] == row.target[4] {
            scored.value += 1;
        }
    }
    Ok(scored)
}

fn question_cues(model: &TypedTransformer, rows: &[Sample]) -> Result<Vec<CueCount>> {
    let questions: Vec<&Sample> = rows.iter().filter(|row| row.op == 1).collect();
    if questions.is_empty() {
        return Ok(Vec::new());
    }
    let sentences: Vec<&str> = questions.iter().map(|row| row.sentence.as_str()).collect();
    let preds = model.classify(&sentences).map_err(|error| anyhow::anyhow!("{error}"))?;
    let mut map: BTreeMap<String, (u32, u32)> = BTreeMap::new();
    for (row, pred) in questions.iter().zip(preds) {
        let cue = span_text(&row.sentence, row.cues[0]).to_string();
        let entry = map.entry(cue).or_insert((0, 0));
        entry.1 += 1;
        if pred[0] == row.target[0] {
            entry.0 += 1;
        }
    }
    Ok(map.into_iter().map(|(cue, (correct, total))| CueCount { cue, correct, total }).collect())
}

fn predict_one(model: &TypedTransformer, sentence: &str) -> Result<[u32; 5]> {
    let preds = model.classify(&[sentence]).map_err(|error| anyhow::anyhow!("{error}"))?;
    preds.into_iter().next().ok_or_else(|| anyhow::anyhow!("the live sentence was not scored"))
}

fn model_is_local() -> bool {
    TypedTransformer::with_local(&Device::Cpu)
        .ok()
        .map(|model| model.local_store && !model.op_local && !model.word_store && model.parameter_count() == ROLE_PARAMS)
        .unwrap_or(false)
}

fn watched(dir: &Path) -> Vec<Option<Vec<u8>>> {
    WATCHED.iter().map(|name| std::fs::read(dir.join(name)).ok()).collect()
}

impl Fields {
    fn empty() -> Self {
        Self {
            complete: 0,
            total: 0,
            op: 0,
            entity: 0,
            context: 0,
            value: 0,
            query_op: 0,
            query_n: 0,
            assert_op: 0,
            assert_n: 0,
            negate_op: 0,
            negate_n: 0,
        }
    }
}

fn corpus() -> Corpus {
    let entities = [Entity::Sky, Entity::Grass, Entity::Snow, Entity::Coal, Entity::Sun];
    let contexts = [Ctx::ClearDay, Ctx::Night, Ctx::Overcast, Ctx::Sunset];
    let colors = [Value::Black, Value::Green];
    let mut questions = Vec::new();
    let mut pairs = Vec::new();
    let mut rehearsal = Vec::new();
    let mut val = Vec::new();
    let mut fresh = Vec::new();
    let mut regression = Vec::new();
    let mut omitted = 0usize;
    for entity in entities {
        for ctx in contexts {
            push(&mut questions, &mut omitted, which(ctx, entity), Op::Query, entity, ctx, None, "which");
            push(&mut questions, &mut omitted, what(ctx, entity), Op::Query, entity, ctx, None, "what");
            push(&mut questions, &mut omitted, ask(ctx, entity), Op::Query, entity, ctx, None, "ask");
            push(&mut questions, &mut omitted, how(ctx, entity), Op::Query, entity, ctx, None, "how");
            push(&mut questions, &mut omitted, show_by(entity, ctx), Op::Query, entity, ctx, None, "show");
            push(&mut val, &mut omitted, show(ctx, entity), Op::Query, entity, ctx, None, "show");
            push(&mut val, &mut omitted, tell_swapped(entity, ctx), Op::Query, entity, ctx, None, "tell");
            push(&mut val, &mut omitted, how_middle(entity, ctx), Op::Query, entity, ctx, None, "how");
            push(&mut fresh, &mut omitted, scan(ctx, entity), Op::Query, entity, ctx, None, "scan");
            push(&mut fresh, &mut omitted, probe_swapped(entity, ctx), Op::Query, entity, ctx, None, "probe");
            push(&mut fresh, &mut omitted, seek(ctx, entity), Op::Query, entity, ctx, None, "seek");
            push(&mut regression, &mut omitted, tell(ctx, entity), Op::Query, entity, ctx, None, "tell");
            for color in colors {
                let asserted = appears(entity, color, ctx);
                let denied = appears_not(entity, color, ctx);
                if denied == LIVE_MISS {
                    push(&mut rehearsal, &mut omitted, asserted, Op::Assert, entity, ctx, Some(color), "appears");
                    push(&mut regression, &mut omitted, denied, Op::Negate, entity, ctx, Some(color), "not");
                } else {
                    match (
                        make(&asserted, Op::Assert, entity, ctx, Some(color), "appears"),
                        make(&denied, Op::Negate, entity, ctx, Some(color), "not"),
                    ) {
                        (Some(left), Some(right)) => pairs.push((left, right)),
                        (Some(left), None) => {
                            rehearsal.push(left);
                            omitted += 1;
                        }
                        _ => omitted += 1,
                    }
                }
                let plain = is_sentence(ctx, entity, color);
                let negated = is_not(ctx, entity, color);
                if let (Some(left), Some(right)) = (
                    make(&plain, Op::Assert, entity, ctx, Some(color), "is"),
                    make(&negated, Op::Negate, entity, ctx, Some(color), "not"),
                ) {
                    pairs.push((left, right));
                } else {
                    omitted += 1;
                }
            }
            push(&mut val, &mut omitted, appears_at(entity, Value::Black, ctx), Op::Assert, entity, ctx, Some(Value::Black), "appears");
            push(&mut val, &mut omitted, state(ctx, entity, Value::Green), Op::Assert, entity, ctx, Some(Value::Green), "state");
            push(&mut val, &mut omitted, swapped_is_not(entity, Value::Green, ctx), Op::Negate, entity, ctx, Some(Value::Green), "not");
            push(&mut val, &mut omitted, nix(Value::Black, ctx, entity), Op::Negate, entity, ctx, Some(Value::Black), "nix");
            push(&mut fresh, &mut omitted, hold(entity, ctx, Value::Black), Op::Assert, entity, ctx, Some(Value::Black), "hold");
            push(&mut fresh, &mut omitted, no_color(Value::Black, ctx, entity), Op::Negate, entity, ctx, Some(Value::Black), "no");
        }
    }
    Corpus { questions, pairs, rehearsal, val, fresh, regression, omitted }
}

fn push(bucket: &mut Vec<Sample>, omitted: &mut usize, sentence: String, op: Op, entity: Entity, ctx: Ctx, value: Option<Value>, cue: &str) {
    match make(&sentence, op, entity, ctx, value, cue) {
        Some(row) => bucket.push(row),
        None => *omitted += 1,
    }
}

fn make(sentence: &str, op: Op, entity: Entity, ctx: Ctx, value: Option<Value>, cue: &str) -> Option<Sample> {
    if sentence.len() > 32 {
        return None;
    }
    let target = label_ids(Ir { op, entity, ctx, value });
    let third = value.map(color_word);
    let spans = [
        word_span(sentence, entity_word(entity)),
        word_span(sentence, when_word(ctx)),
        match third {
            Some(word) => word_span(sentence, word),
            None => (0, 0),
        },
    ];
    let cue_span = word_span(sentence, cue);
    if cue_span.1 <= cue_span.0 {
        return None;
    }
    Some(Sample { sentence: sentence.to_string(), target, spans, cues: vec![cue_span], op: target[0] })
}

fn corpus_holds(corpus: &Corpus) -> bool {
    let mut seen = BTreeSet::new();
    let mut rows = Vec::new();
    rows.extend(corpus.questions.iter());
    for (left, right) in &corpus.pairs {
        rows.push(left);
        rows.push(right);
    }
    rows.extend(corpus.rehearsal.iter());
    rows.extend(corpus.val.iter());
    rows.extend(corpus.fresh.iter());
    rows.extend(corpus.regression.iter());
    let unique = rows.iter().all(|row| seen.insert(row.sentence.clone()));
    let val_cues = corpus
        .val
        .iter()
        .filter(|row| row.op == 1)
        .map(|row| span_text(&row.sentence, row.cues[0]))
        .collect::<BTreeSet<_>>();
    let cue_moves = corpus.val.iter().any(|row| row.op == 1 && !row.sentence.starts_with(span_text(&row.sentence, row.cues[0])));
    let counts = |rows: &[Sample], op: u32| rows.iter().filter(|row| row.op == op).count();
    unique
        && val_cues.len() >= 3
        && cue_moves
        && counts(&corpus.val, 0) > 0
        && counts(&corpus.val, 1) > 0
        && counts(&corpus.val, 2) > 0
        && corpus.questions.len() == 100
        && corpus.pairs.len() == 75
        && corpus.rehearsal.len() == 5
        && corpus.val.len() == 140
        && corpus.fresh.len() == 100
        && corpus.regression.len() == 21
        && corpus.omitted == 4
        && corpus.regression.iter().filter(|row| row.sentence.starts_with("tell ")).count() == 20
        && corpus.regression.iter().any(|row| row.sentence == LIVE_MISS && row.op == 2)
        && rows.iter().filter(|row| row.sentence == LIVE_MISS).count() == 1
        && !corpus.questions.iter().chain(corpus.val.iter()).chain(corpus.fresh.iter()).any(|row| row.sentence == LIVE_MISS || row.sentence.starts_with("tell ") && corpus.regression.iter().any(|held| held.sentence == row.sentence))
        && corpus.pairs.iter().all(|(left, right)| left.sentence != LIVE_MISS && right.sentence != LIVE_MISS)
        && !structural(LIVE_MISS)
        && rows.iter().all(|row| row.sentence.len() <= 32 && decisive_cue(row))
}

fn decisive_cue(row: &Sample) -> bool {
    if row.cues.len() != 1 {
        return false;
    }
    let text = span_text(&row.sentence, row.cues[0]);
    if matches!(text, "by" | "at") {
        return false;
    }
    match row.op {
        2 if row.sentence.contains(" not ") => text == "not",
        2 => text == "nix" || text == "no",
        1 => matches!(text, "which" | "what" | "ask" | "how" | "show" | "tell" | "scan" | "probe" | "seek"),
        0 if row.sentence.contains("appears") => text == "appears",
        0 if row.sentence.contains(" is ") => text == "is",
        0 if row.sentence.starts_with("state ") => text == "state",
        0 if row.sentence.starts_with("hold ") => text == "hold",
        _ => false,
    }
}

fn span_text(sentence: &str, span: (usize, usize)) -> &str {
    sentence.get(span.0..span.1).unwrap_or("")
}

fn structural(sentence: &str) -> bool {
    bind(sentence).is_ok() || ordinary(sentence).is_some() || super::rust_parse(sentence).is_some()
}

fn word_span(sentence: &str, word: &str) -> (usize, usize) {
    if word.is_empty() {
        return (0, 0);
    }
    let bytes = sentence.as_bytes();
    let mut from = 0usize;
    while let Some(found) = sentence[from..].find(word) {
        let start = from + found;
        let end = start + word.len();
        let before = start == 0 || !bytes[start - 1].is_ascii_alphabetic();
        let after = end == bytes.len() || !bytes[end].is_ascii_alphabetic();
        if before && after {
            return (start, end);
        }
        from = start + 1;
    }
    (0, 0)
}

fn appears(entity: Entity, value: Value, ctx: Ctx) -> String {
    format!("{} appears {} by {}", entity_word(entity), color_word(value), when_word(ctx))
}

fn appears_not(entity: Entity, value: Value, ctx: Ctx) -> String {
    format!("{} appears not {} by {}", entity_word(entity), color_word(value), when_word(ctx))
}

fn appears_at(entity: Entity, value: Value, ctx: Ctx) -> String {
    format!("{} appears {} at {}", entity_word(entity), color_word(value), when_word(ctx))
}

fn is_sentence(ctx: Ctx, entity: Entity, value: Value) -> String {
    format!("{} {} is {}", when_word(ctx), entity_word(entity), color_word(value))
}

fn is_not(ctx: Ctx, entity: Entity, value: Value) -> String {
    format!("{} {} is not {}", when_word(ctx), entity_word(entity), color_word(value))
}

fn swapped_is_not(entity: Entity, value: Value, ctx: Ctx) -> String {
    format!("{} is not {} {}", entity_word(entity), color_word(value), when_word(ctx))
}

fn which(ctx: Ctx, entity: Entity) -> String {
    format!("which {} {}", when_word(ctx), entity_word(entity))
}

fn what(ctx: Ctx, entity: Entity) -> String {
    format!("what {} {}", when_word(ctx), entity_word(entity))
}

fn ask(ctx: Ctx, entity: Entity) -> String {
    format!("ask {} {}", when_word(ctx), entity_word(entity))
}

fn how(ctx: Ctx, entity: Entity) -> String {
    format!("how {} {}", when_word(ctx), entity_word(entity))
}

fn how_middle(entity: Entity, ctx: Ctx) -> String {
    format!("{} how {}", entity_word(entity), when_word(ctx))
}

fn show(ctx: Ctx, entity: Entity) -> String {
    format!("show {} {}", when_word(ctx), entity_word(entity))
}

fn show_by(entity: Entity, ctx: Ctx) -> String {
    format!("show {} by {}", entity_word(entity), when_word(ctx))
}

fn tell(ctx: Ctx, entity: Entity) -> String {
    format!("tell {} {}", when_word(ctx), entity_word(entity))
}

fn tell_swapped(entity: Entity, ctx: Ctx) -> String {
    format!("tell {} {}", entity_word(entity), when_word(ctx))
}

fn scan(ctx: Ctx, entity: Entity) -> String {
    format!("scan {} {}", when_word(ctx), entity_word(entity))
}

fn probe_swapped(entity: Entity, ctx: Ctx) -> String {
    format!("probe {} {}", entity_word(entity), when_word(ctx))
}

fn seek(ctx: Ctx, entity: Entity) -> String {
    format!("seek {} {}", when_word(ctx), entity_word(entity))
}

fn state(ctx: Ctx, entity: Entity, value: Value) -> String {
    format!("state {} {} {}", when_word(ctx), entity_word(entity), color_word(value))
}

fn hold(entity: Entity, ctx: Ctx, value: Value) -> String {
    format!("hold {} {} {}", entity_word(entity), when_word(ctx), color_word(value))
}

fn nix(value: Value, ctx: Ctx, entity: Entity) -> String {
    format!("nix {} {} {}", color_word(value), when_word(ctx), entity_word(entity))
}

fn no_color(value: Value, ctx: Ctx, entity: Entity) -> String {
    format!("no {} {} {}", color_word(value), when_word(ctx), entity_word(entity))
}

fn entity_word(entity: Entity) -> &'static str {
    match entity {
        Entity::Sky => "sky",
        Entity::Grass => "grass",
        Entity::Snow => "snow",
        Entity::Coal => "coal",
        Entity::Sun => "sun",
    }
}

fn when_word(ctx: Ctx) -> &'static str {
    match ctx {
        Ctx::ClearDay => "day",
        Ctx::Night => "night",
        Ctx::Overcast => "clouds",
        Ctx::Sunset => "sunset",
    }
}

fn color_word(value: Value) -> &'static str {
    match value {
        Value::Blue => "blue",
        Value::Green => "green",
        Value::White => "white",
        Value::Black => "black",
        Value::Yellow => "yellow",
        Value::Gray => "gray",
        Value::Orange => "orange",
        Value::Dark => "dark",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table_baseline() -> Fields {
        Fields {
            complete: 45,
            total: 60,
            op: 55,
            entity: 50,
            context: 60,
            value: 60,
            query_op: 20,
            query_n: 20,
            assert_op: 15,
            assert_n: 20,
            negate_op: 20,
            negate_n: 20,
        }
    }

    fn table_step() -> Fields {
        Fields {
            complete: 0,
            total: 60,
            op: 60,
            entity: 57,
            context: 59,
            value: 60,
            query_op: 20,
            query_n: 20,
            assert_op: 20,
            assert_n: 20,
            negate_op: 20,
            negate_n: 20,
        }
    }

    #[test]
    fn a_saturated_question_field_is_not_the_objective() {
        let baseline = table_baseline();
        assert_eq!(objective_label(&baseline), "assert+entity");
        assert_eq!(objective(&baseline, &baseline), 65);
        assert_eq!(field_sum(&baseline), 225);
        assert_eq!(keep_weights(&baseline, &baseline, 65, 225), Keep::Pass);
    }

    #[test]
    fn the_step_that_lost_one_context_is_a_lesson_not_authority() {
        let baseline = table_baseline();
        let step = table_step();
        assert_eq!(objective(&step, &baseline), 77);
        assert_eq!(field_sum(&step), 236);
        assert!(!guards_hold(&step, &baseline));
        assert_eq!(keep_weights(&step, &baseline, 65, 225), Keep::Lesson);
        let mut held = baseline;
        held.assert_op = 16;
        assert_eq!(keep_weights(&held, &baseline, 65, 225), Keep::Candidate);
        let mut only_context = baseline;
        only_context.context = 59;
        assert_eq!(keep_weights(&only_context, &baseline, 65, 225), Keep::Pass);
    }

    #[test]
    fn validation_questions_use_more_than_one_cue_and_the_old_tell_stays_out() {
        let corpus = corpus();
        assert!(corpus_holds(&corpus));
        assert!(model_is_local());
        assert!(corpus.val.iter().any(|row| row.sentence == "show day sky"));
        assert!(corpus.val.iter().any(|row| row.sentence == "tell sky day"));
        assert!(corpus.val.iter().any(|row| row.sentence == "sky how day"));
        assert!(corpus.regression.iter().any(|row| row.sentence == "tell day sky"));
        assert!(corpus.fresh.iter().any(|row| row.sentence.starts_with("scan ")));
        assert!(!corpus.val.iter().any(|row| row.sentence.starts_with("scan ")));
        let live = corpus.regression.iter().find(|row| row.sentence == LIVE_MISS).unwrap();
        assert_eq!(live.target, [2, 3, 0, 3, 3]);
        assert_eq!(span_text(&live.sentence, live.cues[0]), "not");
    }

    #[test]
    fn a_one_step_lesson_does_not_replace_the_contrast_checkpoint_or_store_a_fact() {
        let dir = std::env::temp_dir().join(format!("maslow_v09124_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut model = TypedTransformer::with_local(&Device::Cpu).unwrap();
        super::super::super::seed_roles(&mut model, 1).unwrap();
        model.save_weights(&dir.join(PRIOR)).unwrap();
        let prior = std::fs::read(dir.join(PRIOR)).unwrap();
        std::fs::write(dir.join("maslow_v0911_reader.safetensors"), b"reader").unwrap();
        std::fs::write(dir.join("maslow_v0911_gate.json"), b"[]").unwrap();
        std::fs::write(dir.join("maslow_v0912_reader.safetensors"), b"breadth").unwrap();
        std::fs::write(dir.join("maslow_v0912_gate.json"), b"[]").unwrap();
        std::fs::write(dir.join("maslow_v09121_reader.safetensors"), b"local").unwrap();
        std::fs::write(dir.join("maslow_v09121_gate.json"), b"[]").unwrap();
        std::fs::write(dir.join("maslow_v09122_gate.json"), b"[]").unwrap();
        std::fs::write(dir.join("maslow_v095_facts.json"), b"{\"facts\":{}}").unwrap();
        run_capped(&dir, 1, &[SEEDS[0]]).unwrap();
        assert_eq!(std::fs::read(dir.join(PRIOR)).unwrap(), prior);
        assert_eq!(std::fs::read(dir.join("maslow_v0911_reader.safetensors")).unwrap(), b"reader");
        assert_eq!(std::fs::read(dir.join("maslow_v0912_reader.safetensors")).unwrap(), b"breadth");
        assert_eq!(std::fs::read(dir.join("maslow_v09121_reader.safetensors")).unwrap(), b"local");
        assert_eq!(std::fs::read(dir.join("maslow_v095_facts.json")).unwrap(), b"{\"facts\":{}}");
        assert!(!dir.join("maslow_v09124_facts.json").exists());
        let saved: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("maslow_v09124_experience.json")).unwrap()).unwrap();
        assert_eq!(saved["protocol_ok"], true);
        assert_eq!(saved["prior_replaced"], false);
        assert_eq!(saved["facts_stored"], 0);
        assert_eq!(saved["lesson_authority"], false);
        assert_eq!(saved["fresh_chose_the_seed"], false);
        assert_eq!(saved["regression_chose_the_seed"], false);
        assert_eq!(saved["parameters"], ROLE_PARAMS);
        assert_eq!(saved["live_target"], serde_json::json!([2, 3, 0, 3, 3]));
        assert!(saved["baseline_question_cues"].as_array().unwrap().len() >= 3);
        let gate: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(dir.join(GATE_FILE)).unwrap()).unwrap();
        assert_eq!(gate[0]["learning_steps_used"], 1);
        if saved["candidate_committed"] == false {
            assert_eq!(gate[0]["success"], false);
            assert!(gate[0]["checkpoint_id"].is_null());
            assert!(!dir.join(CHECKPOINT).exists());
        }
        if saved["lesson_preserved"] == true {
            assert!(dir.join(LESSON).is_file());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
