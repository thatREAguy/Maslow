//! v0.9.12.3 question lesson.
//! Continues the accepted contrast checkpoint. It does not train a new reader.
//! Questions are the positive examples. Assertions and negations are rehearsed.
//! The operation pointer is supervised on one decisive cue.
//! A higher question count that drops another field is kept as a lesson and is not authority.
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
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::Instant;

const SEEDS: [u64; 4] = [0x0091_0001, 0x0091_0002, 0x0091_0003, 0x0091_0004];
const STEP_CAP: u32 = 120;
const PATIENCE: u32 = 40;
const VAL_EVERY: u32 = 10;
const LAMBDA: f64 = 0.5;
const TASK: &str = "reader_training";
const CORPUS: &str = "reader_v09123";
const STRATEGY: &str = "local-0.50-questions";
const PRIOR: &str = "maslow_v09122_reader.safetensors";
const CHECKPOINT: &str = "maslow_v09123_reader.safetensors";
const LESSON: &str = "maslow_v09123_lesson.safetensors";
const GATE_FILE: &str = "maslow_v09123_gate.json";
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

struct SeedRun {
    seed: u64,
    steps: u32,
    best_query: u32,
    saved: bool,
    lesson_query: u32,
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
    baseline_validation: Fields,
    checkpoint_validation: Fields,
    checkpoint_fresh: Fields,
    checkpoint_regression: Fields,
    lesson_preserved: bool,
    lesson_authority: bool,
    lesson_validation: Fields,
    guards_held: bool,
    question_improved: bool,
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
        anyhow::bail!("REFUSE: {PRIOR} is not here. questions continues that contrast checkpoint and does not train a new reader.");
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
    let baseline = score(&prior_model, &corpus.val)?;
    drop(prior_model);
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
                    best_query: baseline.query_op,
                    saved: false,
                    lesson_query: baseline.query_op,
                    lesson_saved: false,
                    elapsed_ms: 0,
                    path: dir.join(format!("maslow_v09123_{seed:08x}.safetensors")),
                    lesson_path: dir.join(format!("maslow_v09123_{seed:08x}_lesson.safetensors")),
                    fault: Some(error.to_string()),
                });
                break;
            }
        }
    }
    if runs.is_empty() {
        anyhow::bail!("the question lesson did not start");
    }
    let chosen = runs
        .iter()
        .filter(|run| run.saved && run.fault.is_none())
        .max_by_key(|run| (run.best_query, std::cmp::Reverse(run.seed)));
    let lesson_choice = runs
        .iter()
        .filter(|run| run.lesson_saved && run.fault.is_none())
        .max_by_key(|run| (run.lesson_query, std::cmp::Reverse(run.seed)));
    let (val_now, fresh_now, regression_now, live_predicted, scored_from) = match chosen {
        Some(run) => match open_local(&run.path) {
            Ok(model) => {
                let val_now = score(&model, &corpus.val)?;
                let fresh_now = score(&model, &corpus.fresh)?;
                let regression_now = score(&model, &corpus.regression)?;
                let live_predicted = predict_one(&model, LIVE_MISS)?;
                drop(model);
                (val_now, fresh_now, regression_now, live_predicted, "candidate")
            }
            Err(_) => score_prior(&prior, &corpus)?,
        },
        None => score_prior(&prior, &corpus)?,
    };
    let guards_held = guards_hold(&val_now, &baseline);
    let question_improved = val_now.query_op > baseline.query_op && scored_from == "candidate";
    let improved = question_improved && guards_held && chosen.is_some();
    let steps_used: u64 = runs.iter().map(|run| run.steps as u64).sum();
    let live_target = corpus
        .regression
        .iter()
        .find(|row| row.sentence == LIVE_MISS)
        .map(|row| row.target)
        .unwrap_or([9, 9, 9, 9, 9]);
    let rate = |count: u32, total: u32| if total == 0 { 0.0 } else { count as f64 / total as f64 };
    let lesson_file = dir.join(LESSON);
    let lesson_preserved = match lesson_choice {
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
    let lesson_validation = if lesson_preserved {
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
    let mut outcome = ExtremeOutcome {
        task_type: TASK.into(),
        corpus_id: CORPUS.into(),
        strategy: STRATEGY.into(),
        success: improved,
        initial_loss: None,
        final_loss: None,
        held_out_accuracy: Some(rate(regression_now.query_op, regression_now.query_n)),
        validation_loss_before: None,
        validation_loss_after: None,
        accuracy_before: Some(rate(baseline.query_op, baseline.query_n)),
        accuracy_after: Some(rate(val_now.query_op, val_now.query_n)),
        improvement_per_step: None,
        validation_predictions: Some(corpus.val.len() as u64),
        elapsed_ms: started.elapsed().as_millis() as u64,
        inference_credits_used: 0,
        learning_steps_used: steps_used,
        checkpoint_id: None,
        note: Some(format!(
            "question {}/{} -> {}/{}; assert {}/{} -> {}/{}; negate {}/{} -> {}/{}; entity {} -> {}; context {} -> {}; value {} -> {}; lesson {}",
            baseline.query_op,
            baseline.query_n,
            val_now.query_op,
            val_now.query_n,
            baseline.assert_op,
            baseline.assert_n,
            val_now.assert_op,
            val_now.assert_n,
            baseline.negate_op,
            baseline.negate_n,
            val_now.negate_op,
            val_now.negate_n,
            baseline.entity,
            val_now.entity,
            baseline.context,
            val_now.context,
            baseline.value,
            val_now.value,
            if lesson_preserved { lesson_validation.query_op } else { baseline.query_op }
        )),
        train_accuracy_before: None,
        train_accuracy_after: None,
    };
    let checkpoint = dir.join(CHECKPOINT);
    let committed = if improved {
        let path = &chosen.unwrap().path;
        let attempt = dir.join("maslow_v09123_reader.attempt.safetensors");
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
                failed.accuracy_before = Some(rate(baseline.query_op, baseline.query_n));
                failed.accuracy_after = Some(rate(val_now.query_op, val_now.query_n));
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
        && !dir.join("maslow_v09123_facts.json").exists()
        && lesson_file != checkpoint
        && !lesson_authority
        && (!lesson_preserved || lesson_file.is_file())
        && (!committed || (question_improved && guards_held));
    let report = Report {
        protocol_ok,
        parameters: ROLE_PARAMS,
        representation: "local",
        prior_replaced: before[6] != after[6],
        candidate_committed: committed,
        scored_from,
        baseline_validation: baseline,
        checkpoint_validation: val_now,
        checkpoint_fresh: fresh_now,
        checkpoint_regression: regression_now,
        lesson_preserved,
        lesson_authority,
        lesson_validation,
        guards_held,
        question_improved: committed && question_improved,
        live_sentence: LIVE_MISS,
        live_target,
        live_predicted,
        fresh_chose_the_seed: false,
        regression_chose_the_seed: false,
        omitted_over_32: corpus.omitted,
        facts_stored: 0,
    };
    std::fs::write(dir.join("maslow_v09123_experience.json"), serde_json::to_string_pretty(&report)?)?;
    println!("=== QUESTIONS v0.9.12.3 ===");
    println!("Parameters {ROLE_PARAMS}. Continued the contrast checkpoint. A question is a lesson. A dropped field is kept for learning and is not authority.");
    println!("Validation includes assertions, negations, and questions. Validation question count chooses. Assert, negate, entity, context, and value are not allowed to fall.");
    println!("Fresh wording and the regression set do not choose.");
    println!(
        "Questions {}. Rehearsal pairs {}. Unpaired asserts {}. Validation {}. Fresh {}. Regression {}. Omitted {}.",
        corpus.questions.len(),
        corpus.pairs.len(),
        corpus.rehearsal.len(),
        corpus.val.len(),
        corpus.fresh.len(),
        corpus.regression.len(),
        corpus.omitted
    );
    for run in &runs {
        println!(
            "  seed {:08x} steps {} best question {} saved {} lesson {} preserved {} elapsed {}ms",
            run.seed, run.steps, run.best_query, run.saved, run.lesson_query, run.lesson_saved, run.elapsed_ms
        );
    }
    print_fields("baseline validation", &baseline);
    print_fields("scored validation", &val_now);
    print_fields("scored fresh", &fresh_now);
    print_fields("scored regression", &regression_now);
    if lesson_preserved {
        print_fields("lesson validation", &lesson_validation);
    }
    println!(
        "Scored from {scored_from}. Candidate committed: {committed}. Guards held: {guards_held}. Question improved: {}. Lesson preserved: {lesson_preserved}. Lesson authority: {lesson_authority}.",
        committed && question_improved
    );
    println!("  {LIVE_MISS}");
    println!("  predicted {live_predicted:?} target {live_target:?}");
    println!("The v0.9.11 reader, the v0.9.12 candidate, the v0.9.12.1 checkpoint, and the v0.9.12.2 checkpoint were not replaced. No fact was stored.");
    if protocol_ok {
        println!("PASS: the question protocol held. A score is not a promotion.");
        println!("The v0.9.11 reader stays in service. This is not a 99.4% result.");
        Ok(())
    } else {
        println!("FAIL: the question protocol did not hold.");
        anyhow::bail!("questions protocol")
    }
}

fn score_prior(prior: &Path, corpus: &Corpus) -> Result<(Fields, Fields, Fields, [u32; 5], &'static str)> {
    let model = open_local(prior)?;
    let val_now = score(&model, &corpus.val)?;
    let fresh_now = score(&model, &corpus.fresh)?;
    let regression_now = score(&model, &corpus.regression)?;
    let live_predicted = predict_one(&model, LIVE_MISS)?;
    Ok((val_now, fresh_now, regression_now, live_predicted, "prior"))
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

fn guards_hold(now: &Fields, baseline: &Fields) -> bool {
    now.assert_op >= baseline.assert_op
        && now.negate_op >= baseline.negate_op
        && now.entity >= baseline.entity
        && now.context >= baseline.context
        && now.value >= baseline.value
}

fn keep_weights(now: &Fields, baseline: &Fields, best_candidate: u32, best_lesson: u32) -> Keep {
    let guards = guards_hold(now, baseline);
    if now.query_op > best_candidate && guards {
        Keep::Candidate
    } else if now.query_op > best_lesson && !guards {
        Keep::Lesson
    } else {
        Keep::Pass
    }
}

fn train_seed(dir: &Path, corpus: &Corpus, prior: &Path, seed: u64, step_cap: u32, baseline: Fields) -> Result<SeedRun> {
    let mut model = open_local(prior)?;
    if corpus.questions.is_empty() || corpus.pairs.is_empty() {
        anyhow::bail!("the question lesson has no questions or no rehearsal pairs");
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
    let path = dir.join(format!("maslow_v09123_{seed:08x}.safetensors"));
    let lesson_path = dir.join(format!("maslow_v09123_{seed:08x}_lesson.safetensors"));
    let mut steps = 0u32;
    let mut since_best = 0u32;
    let mut best_query = baseline.query_op;
    let mut best_lesson = baseline.query_op;
    let mut saved = false;
    let mut lesson_saved = false;
    let mut fault = None;
    let started = Instant::now();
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
        match keep_weights(&fields, &baseline, best_query, best_lesson) {
            Keep::Candidate => {
                best_query = fields.query_op;
                since_best = 0;
                saved = true;
                if let Err(error) = model.save_weights(&path) {
                    fault = Some(error.to_string());
                    saved = false;
                    break;
                }
            }
            Keep::Lesson => {
                best_lesson = fields.query_op;
                lesson_saved = true;
                since_best += VAL_EVERY;
                if let Err(error) = model.save_weights(&lesson_path) {
                    fault = Some(error.to_string());
                    lesson_saved = false;
                    break;
                }
            }
            Keep::Pass => since_best += VAL_EVERY,
        }
        if steps % 20 == 0 || steps == step_cap {
            println!(
                "  seed {seed:08x} step {steps}: val query {}/{} assert {}/{} negate {}/{} entity {} context {} value {} best question {best_query} lesson {best_lesson}",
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
        best_query,
        saved,
        lesson_query: best_lesson,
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
            push(&mut questions, &mut omitted, ask(ctx, entity), Op::Query, entity, ctx, None, "ask");
            push(&mut questions, &mut omitted, how(ctx, entity), Op::Query, entity, ctx, None, "how");
            push(&mut questions, &mut omitted, what(ctx, entity), Op::Query, entity, ctx, None, "what");
            push(&mut val, &mut omitted, show(ctx, entity), Op::Query, entity, ctx, None, "show");
            push(&mut fresh, &mut omitted, scan(ctx, entity), Op::Query, entity, ctx, None, "scan");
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
            push(&mut val, &mut omitted, swapped_is_not(entity, Value::Green, ctx), Op::Negate, entity, ctx, Some(Value::Green), "not");
            push(&mut fresh, &mut omitted, state(ctx, entity, Value::Black), Op::Assert, entity, ctx, Some(Value::Black), "state");
            push(&mut fresh, &mut omitted, nix(Value::Green, ctx, entity), Op::Negate, entity, ctx, Some(Value::Green), "nix");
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
    let three = |rows: &[&Sample]| {
        let ops = rows.iter().map(|row| row.op).collect::<BTreeSet<_>>();
        ops.contains(&0) && ops.contains(&1) && ops.contains(&2)
    };
    let val_rows: Vec<&Sample> = corpus.val.iter().collect();
    let fresh_rows: Vec<&Sample> = corpus.fresh.iter().collect();
    let counts = |rows: &[&Sample], op: u32| rows.iter().filter(|row| row.op == op).count();
    unique
        && three(&val_rows)
        && three(&fresh_rows)
        && corpus.questions.len() == 80
        && corpus.pairs.len() == 75
        && corpus.rehearsal.len() == 5
        && corpus.val.len() == 60
        && counts(&val_rows, 1) == 20
        && counts(&val_rows, 0) == 20
        && counts(&val_rows, 2) == 20
        && corpus.fresh.len() == 60
        && corpus.regression.len() == 21
        && corpus.omitted == 4
        && corpus.regression.iter().filter(|row| row.op == 1).count() == 20
        && corpus.regression.iter().any(|row| row.sentence == LIVE_MISS && row.op == 2)
        && rows.iter().filter(|row| row.sentence == LIVE_MISS).count() == 1
        && corpus.regression.iter().filter(|row| row.sentence.starts_with("tell ")).count() == 20
        && !corpus.questions.iter().chain(corpus.val.iter()).chain(corpus.fresh.iter()).any(|row| row.sentence.starts_with("tell ") || row.sentence == LIVE_MISS)
        && corpus.pairs.iter().all(|(left, right)| left.sentence != LIVE_MISS && right.sentence != LIVE_MISS)
        && !structural(LIVE_MISS)
        && rows.iter().all(|row| row.sentence.len() <= 32 && decisive_cue(row))
}

fn decisive_cue(row: &Sample) -> bool {
    if row.cues.len() != 1 {
        return false;
    }
    let text = span_text(&row.sentence, row.cues[0]);
    if text == "by" || text == "at" || text == "appears" && row.op == 2 {
        return false;
    }
    match row.op {
        2 if row.sentence.contains(" not ") => text == "not",
        2 => text == "nix",
        1 => row.sentence.starts_with(text) && text != "not" && text != "appears",
        0 if row.sentence.contains("appears") => text == "appears",
        0 if row.sentence.contains(" is ") => text == "is",
        0 => text == "state",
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

fn ask(ctx: Ctx, entity: Entity) -> String {
    format!("ask {} {}", when_word(ctx), entity_word(entity))
}

fn how(ctx: Ctx, entity: Entity) -> String {
    format!("how {} {}", when_word(ctx), entity_word(entity))
}

fn what(ctx: Ctx, entity: Entity) -> String {
    format!("what {} {}", when_word(ctx), entity_word(entity))
}

fn show(ctx: Ctx, entity: Entity) -> String {
    format!("show {} {}", when_word(ctx), entity_word(entity))
}

fn scan(ctx: Ctx, entity: Entity) -> String {
    format!("scan {} {}", when_word(ctx), entity_word(entity))
}

fn tell(ctx: Ctx, entity: Entity) -> String {
    format!("tell {} {}", when_word(ctx), entity_word(entity))
}

fn state(ctx: Ctx, entity: Entity, value: Value) -> String {
    format!("state {} {} {}", when_word(ctx), entity_word(entity), color_word(value))
}

fn nix(value: Value, ctx: Ctx, entity: Entity) -> String {
    format!("nix {} {} {}", color_word(value), when_word(ctx), entity_word(entity))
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

    fn baseline_fields() -> Fields {
        Fields {
            complete: 0,
            total: 60,
            op: 0,
            entity: 60,
            context: 60,
            value: 60,
            query_op: 10,
            query_n: 20,
            assert_op: 18,
            assert_n: 20,
            negate_op: 16,
            negate_n: 20,
        }
    }

    #[test]
    fn validation_has_three_operations_and_tell_stays_a_regression() {
        let corpus = corpus();
        assert!(corpus_holds(&corpus));
        assert!(model_is_local());
        let live = corpus.regression.iter().find(|row| row.sentence == LIVE_MISS).unwrap();
        assert_eq!(live.target[0], 2);
        assert_eq!(live.target[1], 3);
        assert_eq!(live.target[3], 3);
        assert_eq!(live.target[4], 3);
        assert_eq!(span_text(&live.sentence, live.cues[0]), "not");
        assert!(corpus.questions.iter().any(|row| row.sentence == "what sunset coal"));
        assert!(corpus.val.iter().any(|row| row.sentence.starts_with("show ")));
        assert!(corpus.fresh.iter().any(|row| row.sentence.starts_with("scan ")));
    }

    #[test]
    fn a_question_gain_that_drops_context_is_kept_without_authority() {
        let baseline = baseline_fields();
        let mut gained = baseline;
        gained.query_op = 18;
        gained.context = 58;
        assert_eq!(keep_weights(&gained, &baseline, baseline.query_op, baseline.query_op), Keep::Lesson);
        assert_ne!(keep_weights(&gained, &baseline, baseline.query_op, baseline.query_op), Keep::Candidate);
        let mut held = baseline;
        held.query_op = 12;
        assert_eq!(keep_weights(&held, &baseline, baseline.query_op, baseline.query_op), Keep::Candidate);
        assert_eq!(keep_weights(&baseline, &baseline, baseline.query_op, baseline.query_op), Keep::Pass);
        let mut later = gained;
        later.query_op = 19;
        assert_eq!(keep_weights(&later, &baseline, 12, 18), Keep::Lesson);
        let mut smaller = held;
        smaller.query_op = 11;
        assert_eq!(keep_weights(&smaller, &baseline, 12, 10), Keep::Pass);
    }

    #[test]
    fn a_one_step_lesson_does_not_replace_the_contrast_checkpoint_or_store_a_fact() {
        let dir = std::env::temp_dir().join(format!("maslow_v09123_{}", std::process::id()));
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
        assert!(!dir.join("maslow_v09123_facts.json").exists());
        let saved: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("maslow_v09123_experience.json")).unwrap()).unwrap();
        assert_eq!(saved["protocol_ok"], true);
        assert_eq!(saved["prior_replaced"], false);
        assert_eq!(saved["facts_stored"], 0);
        assert_eq!(saved["fresh_chose_the_seed"], false);
        assert_eq!(saved["regression_chose_the_seed"], false);
        assert_eq!(saved["lesson_authority"], false);
        assert_eq!(saved["parameters"], ROLE_PARAMS);
        assert_eq!(saved["live_target"][0], 2);
        assert_eq!(saved["baseline_validation"]["query_n"], 20);
        assert_eq!(saved["baseline_validation"]["assert_n"], 20);
        assert_eq!(saved["baseline_validation"]["negate_n"], 20);
        let gate: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(dir.join(GATE_FILE)).unwrap()).unwrap();
        assert_eq!(gate[0]["learning_steps_used"], 1);
        if saved["candidate_committed"] == false {
            assert_eq!(gate[0]["success"], false);
            assert!(gate[0]["checkpoint_id"].is_null());
            assert!(!dir.join(CHECKPOINT).exists());
        }
        if saved["lesson_preserved"] == true {
            assert!(dir.join(LESSON).is_file());
            assert_ne!(std::fs::read(dir.join(LESSON)).unwrap(), prior);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
