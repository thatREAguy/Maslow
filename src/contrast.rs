//! v0.9.12.2 contrastive operation lesson.
//! Continues the local 70,235-parameter reader. It does not train a new one.
//! An assertion and its negation share entity, context, and value. Only the operation cue changes.
//! The lesson is kept only when validation operation improves and entity, context, and value do not fall.
//! Held-out wording, including the live negation, does not choose. No fact is stored.
//! Earlier readers are not replaced.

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
const STEP_CAP: u32 = 80;
const PATIENCE: u32 = 30;
const VAL_EVERY: u32 = 10;
const LAMBDA: f64 = 0.5;
const TASK: &str = "reader_training";
const CORPUS: &str = "reader_v09122";
const STRATEGY: &str = "local-0.50-contrast";
const PRIOR: &str = "maslow_v09121_reader.safetensors";
const CHECKPOINT: &str = "maslow_v09122_reader.safetensors";
const GATE_FILE: &str = "maslow_v09122_gate.json";
const LIVE_MISS: &str = "coal appears not black by sunset";
const WATCHED: [&str; 7] = [
    "maslow_v0911_reader.safetensors",
    "maslow_v0911_gate.json",
    "maslow_v0912_reader.safetensors",
    "maslow_v0912_gate.json",
    PRIOR,
    "maslow_v09121_gate.json",
    "maslow_v095_facts.json",
];

#[derive(Clone)]
struct Sample {
    sentence: String,
    target: [u32; 5],
    spans: [(usize, usize); 3],
    cues: Vec<(usize, usize)>,
    op: u32,
}

struct Corpus {
    pairs: Vec<(Sample, Sample)>,
    queries: Vec<Sample>,
    val: Vec<Sample>,
    held: Vec<Sample>,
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
}

struct SeedRun {
    seed: u64,
    steps: u32,
    best_op: u32,
    saved: bool,
    elapsed_ms: u64,
    path: PathBuf,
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
    checkpoint_held: Fields,
    fields_held: bool,
    operation_improved: bool,
    live_sentence: &'static str,
    live_target: [u32; 5],
    live_predicted: [u32; 5],
    held_chose_the_seed: bool,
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
        anyhow::bail!("REFUSE: {PRIOR} is not here. contrast continues that local checkpoint and does not train a new reader.");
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
                    best_op: baseline.op,
                    saved: false,
                    elapsed_ms: 0,
                    path: dir.join(format!("maslow_v09122_{seed:08x}.safetensors")),
                    fault: Some(error.to_string()),
                });
                break;
            }
        }
    }
    if runs.is_empty() {
        anyhow::bail!("the contrast lesson did not start");
    }
    let chosen = runs
        .iter()
        .filter(|run| run.saved && run.fault.is_none())
        .max_by_key(|run| (run.best_op, std::cmp::Reverse(run.seed)));
    let (val_now, held_now, live_predicted, scored_from) = match chosen {
        Some(run) => match open_local(&run.path) {
            Ok(model) => {
                let val_now = score(&model, &corpus.val)?;
                let held_now = score(&model, &corpus.held)?;
                let live_predicted = predict_one(&model, LIVE_MISS)?;
                drop(model);
                (val_now, held_now, live_predicted, "candidate")
            }
            Err(_) => score_prior(&prior, &corpus)?,
        },
        None => score_prior(&prior, &corpus)?,
    };
    let fields_held = val_now.entity >= baseline.entity && val_now.context >= baseline.context && val_now.value >= baseline.value;
    let operation_improved = val_now.op > baseline.op && scored_from == "candidate";
    let improved = operation_improved && fields_held && chosen.is_some();
    let steps_used: u64 = runs.iter().map(|run| run.steps as u64).sum();
    let live_target = corpus.held.iter().find(|row| row.sentence == LIVE_MISS).map(|row| row.target).unwrap_or([9, 9, 9, 9, 9]);
    let rate = |complete: u32, total: u32| if total == 0 { 0.0 } else { complete as f64 / total as f64 };
    let mut outcome = ExtremeOutcome {
        task_type: TASK.into(),
        corpus_id: CORPUS.into(),
        strategy: STRATEGY.into(),
        success: improved,
        initial_loss: None,
        final_loss: None,
        held_out_accuracy: Some(rate(held_now.op, held_now.total)),
        validation_loss_before: None,
        validation_loss_after: None,
        accuracy_before: Some(rate(baseline.op, baseline.total)),
        accuracy_after: Some(rate(val_now.op, val_now.total)),
        improvement_per_step: None,
        validation_predictions: Some(corpus.val.len() as u64),
        elapsed_ms: started.elapsed().as_millis() as u64,
        inference_credits_used: 0,
        learning_steps_used: steps_used,
        checkpoint_id: None,
        note: Some(format!(
            "operation {}/{} -> {}/{}; entity {} -> {}; context {} -> {}; value {} -> {}",
            baseline.op, baseline.total, val_now.op, val_now.total, baseline.entity, val_now.entity, baseline.context, val_now.context, baseline.value, val_now.value
        )),
        train_accuracy_before: None,
        train_accuracy_after: None,
    };
    let checkpoint = dir.join(CHECKPOINT);
    let committed = if improved {
        let path = &chosen.unwrap().path;
        let attempt = dir.join("maslow_v09122_reader.attempt.safetensors");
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
                failed.accuracy_before = Some(rate(baseline.op, baseline.total));
                failed.accuracy_after = Some(rate(val_now.op, val_now.total));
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
    }
    let after = watched(dir);
    let protocol_ok = corpus_holds(&corpus)
        && model_is_local()
        && before == after
        && !dir.join("maslow_v09122_facts.json").exists()
        && (!committed || (operation_improved && fields_held));
    let report = Report {
        protocol_ok,
        parameters: ROLE_PARAMS,
        representation: "local",
        prior_replaced: before[4] != after[4],
        candidate_committed: committed,
        scored_from,
        baseline_validation: baseline,
        checkpoint_validation: val_now,
        checkpoint_held: held_now,
        fields_held,
        operation_improved: committed && operation_improved,
        live_sentence: LIVE_MISS,
        live_target,
        live_predicted,
        held_chose_the_seed: false,
        omitted_over_32: corpus.omitted,
        facts_stored: 0,
    };
    std::fs::write(dir.join("maslow_v09122_experience.json"), serde_json::to_string_pretty(&report)?)?;
    println!("=== CONTRAST v0.9.12.2 ===");
    println!("Parameters {ROLE_PARAMS}. Continued the local checkpoint. A missed operation is a lesson, not a stored fact.");
    println!("Validation operation chooses the checkpoint. Entity, context, and value are not allowed to fall. Held-out wording does not choose.");
    println!(
        "Pairs {}. Rehearsal queries {}. Validation {}. Held-out {}. Omitted {}.",
        corpus.pairs.len(),
        corpus.queries.len(),
        corpus.val.len(),
        corpus.held.len(),
        corpus.omitted
    );
    for run in &runs {
        println!(
            "  seed {:08x} steps {} best operation {} saved {} elapsed {}ms",
            run.seed, run.steps, run.best_op, run.saved, run.elapsed_ms
        );
    }
    print_fields("baseline validation", &baseline);
    print_fields("scored validation", &val_now);
    print_fields("scored held", &held_now);
    println!("Scored from {scored_from}. Candidate committed: {committed}. Fields held: {fields_held}. Operation improved: {}.", committed && operation_improved);
    println!("  {LIVE_MISS}");
    println!("  predicted {live_predicted:?} target {live_target:?}");
    println!("The v0.9.11 reader, the v0.9.12 candidate, and the v0.9.12.1 checkpoint were not replaced. No fact was stored.");
    if protocol_ok {
        println!("PASS: the contrast protocol held. A score is not a promotion.");
        println!("The v0.9.11 reader stays in service. This is not a 99.4% result.");
        Ok(())
    } else {
        println!("FAIL: the contrast protocol did not hold.");
        anyhow::bail!("contrast protocol")
    }
}

fn score_prior(prior: &Path, corpus: &Corpus) -> Result<(Fields, Fields, [u32; 5], &'static str)> {
    let model = open_local(prior)?;
    let val_now = score(&model, &corpus.val)?;
    let held_now = score(&model, &corpus.held)?;
    let live_predicted = predict_one(&model, LIVE_MISS)?;
    Ok((val_now, held_now, live_predicted, "prior"))
}

fn print_fields(name: &str, fields: &Fields) {
    println!(
        "  {name} {}/{} op {}/{} entity {}/{} context {}/{} value {}/{}",
        fields.complete, fields.total, fields.op, fields.total, fields.entity, fields.total, fields.context, fields.total, fields.value, fields.total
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

fn train_seed(dir: &Path, corpus: &Corpus, prior: &Path, seed: u64, step_cap: u32, baseline: Fields) -> Result<SeedRun> {
    let mut model = open_local(prior)?;
    if corpus.pairs.is_empty() {
        anyhow::bail!("the contrast lesson has no pairs");
    }
    let mut pair_cursor = 0usize;
    let mut query_cursor = 0usize;
    let mut order: Vec<usize> = (0..corpus.pairs.len()).collect();
    let mut rng = StdRng::seed_from_u64(seed);
    order.shuffle(&mut rng);
    let mut opt = model.optimizer(LEARNING_RATE)?;
    let path = dir.join(format!("maslow_v09122_{seed:08x}.safetensors"));
    let mut steps = 0u32;
    let mut since_best = 0u32;
    let mut best_op = baseline.op;
    let mut saved = false;
    let mut fault = None;
    let started = Instant::now();
    while steps < step_cap {
        let mut sentences = Vec::with_capacity(BATCH);
        let mut targets = Vec::with_capacity(BATCH);
        let mut spans = Vec::with_capacity(BATCH);
        let mut cues = Vec::with_capacity(BATCH);
        let pair_slots = if corpus.queries.is_empty() { BATCH / 2 } else { 3 };
        for _ in 0..pair_slots {
            let pair = &corpus.pairs[order[pair_cursor % order.len()]];
            pair_cursor += 1;
            for sample in [&pair.0, &pair.1] {
                sentences.push(sample.sentence.as_str());
                targets.push(sample.target);
                spans.push(sample.spans);
                cues.push(sample.cues.clone());
            }
        }
        while sentences.len() < BATCH && !corpus.queries.is_empty() {
            let sample = &corpus.queries[query_cursor % corpus.queries.len()];
            query_cursor += 1;
            sentences.push(sample.sentence.as_str());
            targets.push(sample.target);
            spans.push(sample.spans);
            cues.push(sample.cues.clone());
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
        let held_fields = fields.entity >= baseline.entity && fields.context >= baseline.context && fields.value >= baseline.value;
        if fields.op > best_op && held_fields {
            best_op = fields.op;
            since_best = 0;
            saved = true;
            if let Err(error) = model.save_weights(&path) {
                fault = Some(error.to_string());
                saved = false;
                break;
            }
        } else {
            since_best += VAL_EVERY;
        }
        if steps % 20 == 0 || steps == step_cap {
            println!(
                "  seed {seed:08x} step {steps}: val op {}/{} entity {} context {} value {} best op {best_op}",
                fields.op, corpus.val.len(), fields.entity, fields.context, fields.value
            );
        }
        if since_best >= PATIENCE {
            break;
        }
    }
    Ok(SeedRun { seed, steps, best_op, saved, elapsed_ms: started.elapsed().as_millis() as u64, path, fault })
}

fn open_local(path: &Path) -> Result<TypedTransformer> {
    let mut model = TypedTransformer::with_local(&Device::Cpu)?;
    model.load_weights(path).map_err(|error| anyhow::anyhow!("{error}"))?;
    if !model.local_store || model.op_local || model.parameter_count() != ROLE_PARAMS {
        anyhow::bail!("restored reader is not the local configuration");
    }
    Ok(model)
}

fn score(model: &TypedTransformer, rows: &[Sample]) -> Result<Fields> {
    if rows.is_empty() {
        return Ok(Fields { complete: 0, total: 0, op: 0, entity: 0, context: 0, value: 0 });
    }
    let sentences: Vec<&str> = rows.iter().map(|row| row.sentence.as_str()).collect();
    let preds = model.classify(&sentences).map_err(|error| anyhow::anyhow!("{error}"))?;
    let mut scored = Fields { complete: 0, total: rows.len() as u32, op: 0, entity: 0, context: 0, value: 0 };
    for (row, pred) in rows.iter().zip(preds) {
        if pred == row.target {
            scored.complete += 1;
        }
        if pred[0] == row.target[0] {
            scored.op += 1;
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
        .map(|model| model.local_store && !model.op_local && model.parameter_count() == ROLE_PARAMS)
        .unwrap_or(false)
}

fn watched(dir: &Path) -> Vec<Option<Vec<u8>>> {
    WATCHED.iter().map(|name| std::fs::read(dir.join(name)).ok()).collect()
}

fn corpus() -> Corpus {
    let entities = [Entity::Sky, Entity::Grass, Entity::Snow, Entity::Coal, Entity::Sun];
    let contexts = [Ctx::ClearDay, Ctx::Night, Ctx::Overcast, Ctx::Sunset];
    let colors = [Value::Black, Value::Green];
    let mut pairs = Vec::new();
    let mut queries = Vec::new();
    let mut val = Vec::new();
    let mut held = Vec::new();
    let mut omitted = 0usize;
    for entity in entities {
        for ctx in contexts {
            for color in colors {
                let asserted = appears(entity, color, ctx);
                let denied = appears_not(entity, color, ctx);
                if denied == LIVE_MISS {
                    if let Some(row) = make(&asserted, Op::Assert, entity, ctx, Some(color), &["appears", "by"]) {
                        queries.push(row);
                    }
                    if let Some(row) = make(&denied, Op::Negate, entity, ctx, Some(color), &["appears", "not", "by"]) {
                        held.push(row);
                    }
                } else if let (Some(left), Some(right)) = (
                    make(&asserted, Op::Assert, entity, ctx, Some(color), &["appears", "by"]),
                    make(&denied, Op::Negate, entity, ctx, Some(color), &["appears", "not", "by"]),
                ) {
                    pairs.push((left, right));
                } else {
                    omitted += 1;
                }
                let plain = is_sentence(ctx, entity, color);
                let negated = is_not(ctx, entity, color);
                if let (Some(left), Some(right)) = (
                    make(&plain, Op::Assert, entity, ctx, Some(color), &["is"]),
                    make(&negated, Op::Negate, entity, ctx, Some(color), &["is", "not"]),
                ) {
                    pairs.push((left, right));
                } else {
                    omitted += 1;
                }
                let swapped = swapped_is(entity, color, ctx);
                let swapped_neg = swapped_is_not(entity, color, ctx);
                if let Some(row) = make(&swapped, Op::Assert, entity, ctx, Some(color), &["is"]) {
                    val.push(row);
                }
                if let Some(row) = make(&swapped_neg, Op::Negate, entity, ctx, Some(color), &["is", "not"]) {
                    val.push(row);
                }
                let at = appears_at(entity, color, ctx);
                let at_not = appears_not_at(entity, color, ctx);
                match (make(&at, Op::Assert, entity, ctx, Some(color), &["appears", "at"]), make(&at_not, Op::Negate, entity, ctx, Some(color), &["appears", "not", "at"])) {
                    (Some(left), Some(right)) => {
                        val.push(left);
                        val.push(right);
                    }
                    _ => omitted += 1,
                }
            }
            if let Some(row) = make(&what(ctx, entity), Op::Query, entity, ctx, None, &["what"]) {
                queries.push(row);
            }
            if let Some(row) = make(&tell(ctx, entity), Op::Query, entity, ctx, None, &["tell"]) {
                held.push(row);
            }
        }
    }
    Corpus { pairs, queries, val, held, omitted }
}

fn make(sentence: &str, op: Op, entity: Entity, ctx: Ctx, value: Option<Value>, cue_words: &[&str]) -> Option<Sample> {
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
    let cues = cue_words.iter().filter_map(|word| {
        let span = word_span(sentence, word);
        (span.1 > span.0).then_some(span)
    }).collect();
    Some(Sample { sentence: sentence.to_string(), target, spans, cues, op: target[0] })
}

fn corpus_holds(corpus: &Corpus) -> bool {
    let mut seen = BTreeSet::new();
    let mut rows = Vec::new();
    for (left, right) in &corpus.pairs {
        rows.push(left);
        rows.push(right);
    }
    rows.extend(corpus.queries.iter());
    rows.extend(corpus.val.iter());
    rows.extend(corpus.held.iter());
    let unique = rows.iter().all(|row| seen.insert(row.sentence.clone()));
    let contrasted = corpus.pairs.iter().all(|(left, right)| {
        left.target[0] == 0
            && right.target[0] == 2
            && left.target[1] == right.target[1]
            && left.target[3] == right.target[3]
            && left.target[4] == right.target[4]
            && right.sentence != LIVE_MISS
    });
    unique
        && contrasted
        && corpus.omitted == 8
        && corpus.held.iter().any(|row| row.sentence == LIVE_MISS)
        && corpus.pairs.iter().all(|(left, right)| left.sentence != LIVE_MISS && right.sentence != LIVE_MISS)
        && corpus.val.iter().all(|row| row.sentence != LIVE_MISS)
        && corpus.queries.iter().any(|row| row.op == 1)
        && !structural(LIVE_MISS)
        && rows.iter().all(|row| row.sentence.len() <= 32 && !row.cues.is_empty())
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

fn appears_not_at(entity: Entity, value: Value, ctx: Ctx) -> String {
    format!("{} appears not {} at {}", entity_word(entity), color_word(value), when_word(ctx))
}

fn is_sentence(ctx: Ctx, entity: Entity, value: Value) -> String {
    format!("{} {} is {}", when_word(ctx), entity_word(entity), color_word(value))
}

fn is_not(ctx: Ctx, entity: Entity, value: Value) -> String {
    format!("{} {} is not {}", when_word(ctx), entity_word(entity), color_word(value))
}

fn swapped_is(entity: Entity, value: Value, ctx: Ctx) -> String {
    format!("{} is {} {}", entity_word(entity), color_word(value), when_word(ctx))
}

fn swapped_is_not(entity: Entity, value: Value, ctx: Ctx) -> String {
    format!("{} is not {} {}", entity_word(entity), color_word(value), when_word(ctx))
}

fn what(ctx: Ctx, entity: Entity) -> String {
    format!("what {} {}", when_word(ctx), entity_word(entity))
}

fn tell(ctx: Ctx, entity: Entity) -> String {
    format!("tell {} {}", when_word(ctx), entity_word(entity))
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

    #[test]
    fn contrast_pairs_share_the_fields_and_hold_out_the_live_negation() {
        let corpus = corpus();
        assert!(corpus_holds(&corpus));
        assert!(model_is_local());
        assert!(corpus.queries.iter().any(|row| row.sentence == "coal appears black by sunset"));
        assert!(corpus.queries.iter().all(|row| row.sentence != LIVE_MISS));
        let live = corpus.held.iter().find(|row| row.sentence == LIVE_MISS).unwrap();
        assert_eq!(live.target[0], 2);
        assert_eq!(live.target[4], 3);
    }

    #[test]
    fn a_one_step_lesson_does_not_replace_the_local_checkpoint_or_store_a_fact() {
        let dir = std::env::temp_dir().join(format!("maslow_v09122_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut model = TypedTransformer::with_local(&Device::Cpu).unwrap();
        super::super::super::seed_roles(&mut model, 1).unwrap();
        model.save_weights(&dir.join(PRIOR)).unwrap();
        let prior = std::fs::read(dir.join(PRIOR)).unwrap();
        std::fs::write(dir.join("maslow_v0911_reader.safetensors"), b"reader").unwrap();
        std::fs::write(dir.join("maslow_v0912_reader.safetensors"), b"breadth").unwrap();
        std::fs::write(dir.join("maslow_v095_facts.json"), b"{\"facts\":{}}").unwrap();
        run_capped(&dir, 1, &[SEEDS[0]]).unwrap();
        assert_eq!(std::fs::read(dir.join(PRIOR)).unwrap(), prior);
        assert_eq!(std::fs::read(dir.join("maslow_v0911_reader.safetensors")).unwrap(), b"reader");
        assert_eq!(std::fs::read(dir.join("maslow_v0912_reader.safetensors")).unwrap(), b"breadth");
        assert_eq!(std::fs::read(dir.join("maslow_v095_facts.json")).unwrap(), b"{\"facts\":{}}");
        assert!(!dir.join("maslow_v09122_facts.json").exists());
        let saved: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("maslow_v09122_experience.json")).unwrap()).unwrap();
        assert_eq!(saved["protocol_ok"], true);
        assert_eq!(saved["prior_replaced"], false);
        assert_eq!(saved["facts_stored"], 0);
        assert_eq!(saved["held_chose_the_seed"], false);
        assert_eq!(saved["parameters"], ROLE_PARAMS);
        assert!(saved["baseline_validation"]["op"].as_u64().is_some());
        assert_eq!(saved["live_target"][0], 2);
        let gate: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(dir.join(GATE_FILE)).unwrap()).unwrap();
        if saved["candidate_committed"] == false {
            assert_eq!(gate[0]["success"], false);
            assert!(gate[0]["checkpoint_id"].is_null());
            assert!(!dir.join(CHECKPOINT).exists());
        }
        assert_eq!(gate[0]["learning_steps_used"], 1);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
