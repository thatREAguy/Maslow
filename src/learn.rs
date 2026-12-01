//! v0.9.11.3 acquired reading.
//! A failed training attempt is spent and recorded without keeping its weights.
//! A sentence the grammar already parses uses the same admission as `serve`.
//! An uncertain neural reading still cannot write permanent knowledge.

use super::reader::{bind, ordinary};
use super::reconstruct::{admit_ids, reply_built, Built};
use super::{names_from_ids, rust_parse};
use super::super::{label_ids, seed_roles, Ctx, Entity, Ir, Op, TypedTransformer, Value, BATCH, LEARNING_RATE, ROLE_PARAMS};
use crate::gate::{ExtremeOutcome, MaslowGate};
use anyhow::Result;
use candle_core::Device;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::time::Instant;

const SENTENCE: &str = "coal appears black by sunset";
const EQUIVALENT: &str = "what sunset coal";
const CHECKPOINT: &str = "maslow_v0911_reader.safetensors";
const GATE_FILE: &str = "maslow_v0911_gate.json";
const TASK: &str = "reader_training";
const CORPUS: &str = "reader_v0911";
const STRATEGY: &str = "roles-0.50";
const STEP_CAP: u32 = 160;
const LAMBDA: f64 = 0.5;
const SEED: u64 = 0x0091_0001;
/// The typed reader silently keeps only this many bytes. A longer sentence is refused.
const MAX_NEURAL_BYTES: usize = 32;
/// Checkpoint load is 2_000. One forward is 1_000. Both are charged only after authorization.
const READER_TURN_CREDITS: u64 = 3_000;

#[derive(Clone)]
struct Sample {
    sentence: String,
    target: [u32; 5],
    spans: [(usize, usize); 3],
}

#[derive(Serialize)]
struct Report {
    protocol_ok: bool,
    parameters: usize,
    resident_parameters: usize,
    active_parameters: usize,
    trained: bool,
    steps: u32,
    train_complete: u32,
    train_total: usize,
    restores: u64,
    constructions: u64,
    forwards: u64,
    equivalent_forwards: u64,
    credits: u64,
    learning_steps: u64,
    stored: String,
    equivalent: String,
}

pub fn run(dir: &Path) -> Result<()> {
    run_sentence(dir, SENTENCE)
}

pub fn run_sentence(dir: &Path, sentence: &str) -> Result<()> {
    let started = Instant::now();
    let ledger = dir.join("maslow_v095_facts.json");
    if !ledger.is_file() {
        anyhow::bail!("no ledger; learn does not create one");
    }
    let before = std::fs::read(&ledger)?;
    if let Some(ids) = structural_ids(sentence) {
        return structural_sentence(dir, sentence, ids, &before, started.elapsed().as_millis());
    }
    let mut gate = MaslowGate::with_learning_steps(50_000, STEP_CAP as u64);
    let outcome = read_with_gate(dir, sentence, &mut gate, true)?;
    let elapsed_ms = started.elapsed().as_millis();
    let peak = crate::measure::peak_rss_bytes().map(|bytes| bytes.to_string()).unwrap_or_else(|| "unavailable".into());
    match outcome {
        Unfamiliar::Refused(reason) => {
            let ledger_after = std::fs::read(&ledger)?;
            let protocol_ok = (reason == "truncated" || reason == "budget") && ledger_after == before;
            let report = refused_report(reason);
            std::fs::write(dir.join("maslow_v0911_experience.json"), serde_json::to_string_pretty(&report)?)?;
            println!("=== LEARN v0.9.11.3 ===");
            println!("The sentence was refused before the reader was loaded.");
            println!("  {sentence} -> REFUSE {reason} forwards 0");
            println!("trained false steps 0 restores 0 constructions 0 equivalent_forwards 0 credits 0 learning_steps 0 elapsed {elapsed_ms}ms peak_rss {peak}");
            if protocol_ok {
                println!("PASS: the reader was not loaded.");
                println!("This is not a claim that the retained color is true. This is not a 99.4% result.");
                Ok(())
            } else {
                println!("FAIL: a refusal changed the ledger or trusted a checkpoint.");
                anyhow::bail!("learn protocol")
            }
        }
        Unfamiliar::Read(read) => finish_read(dir, sentence, &read, &before, &mut gate, elapsed_ms, &peak),
    }
}

/// The same unfamiliar path `learn` uses, without training and without the byte specialist.
pub(super) fn serve_unfamiliar(dir: &Path, sentence: &str) -> Result<String> {
    let mut gate = MaslowGate::with_learning_steps(50_000, 0);
    match read_with_gate(dir, sentence, &mut gate, false)? {
        Unfamiliar::Refused(reason) => Ok(format!("REFUSE {reason}")),
        Unfamiliar::Read(read) if read.stored == "entered" || read.stored == "kept" => {
            let Some((subject, context, Some(value))) = names_from_ids(read.ids) else {
                return Ok("REFUSE unsupported".into());
            };
            Ok(format!("{} {subject}|{context} {value}", read.stored))
        }
        Unfamiliar::Read(_) => Ok("REFUSE unsupported".into()),
    }
}

#[derive(Debug)]
enum Unfamiliar {
    Refused(&'static str),
    Read(Reading),
}

#[derive(Debug)]
struct Reading {
    ids: [u32; 5],
    stored: String,
    forwards: u64,
    restores: u64,
    constructions: u64,
    credits: u64,
    trained: bool,
    steps: u32,
    train_complete: u32,
    train_total: usize,
    parameters: usize,
    resident_parameters: usize,
    active_parameters: usize,
    learning_steps: u64,
}

fn refused_report(reason: &str) -> Report {
    Report {
        protocol_ok: reason == "truncated" || reason == "budget",
        parameters: 0,
        resident_parameters: 0,
        active_parameters: 0,
        trained: false,
        steps: 0,
        train_complete: 0,
        train_total: 0,
        restores: 0,
        constructions: 0,
        forwards: 0,
        equivalent_forwards: 0,
        credits: 0,
        learning_steps: 0,
        stored: reason.into(),
        equivalent: String::new(),
    }
}

fn finish_read(dir: &Path, sentence: &str, read: &Reading, before: &[u8], gate: &mut MaslowGate, elapsed_ms: u128, peak: &str) -> Result<()> {
    let ledger = dir.join("maslow_v095_facts.json");
    let ledger_after = std::fs::read(&ledger)?;
    let stored_ok = read.stored == "entered" || read.stored == "kept";
    let query = structural_query(read.ids).unwrap_or_else(|| EQUIVALENT.to_string());
    let restores_before = gate.language_restores();
    let budget_after = gate.remaining();
    let equivalent = if stored_ok { recall(dir, &query)? } else { String::new() };
    let equivalent_forwards = if gate.language_restores() == restores_before && gate.remaining() == budget_after { 0 } else { 1 };
    let value = names_from_ids(read.ids).and_then(|(_, _, value)| value).unwrap_or("").to_string();
    let turn_ok = read.parameters == ROLE_PARAMS
        && read.resident_parameters == read.parameters
        && read.active_parameters == 0
        && read.constructions == 0
        && read.restores == 1
        && read.forwards == 1
        && read.credits == READER_TURN_CREDITS
        && equivalent_forwards == 0
        && structural_ids(sentence).is_none();
    let protocol_ok = if stored_ok {
        turn_ok
            && read.ids[0] == 0
            && super::super::ids_to_ir(read.ids).is_some()
            && structural_ids(&query).is_some()
            && equivalent.starts_with("consistent entered:")
            && equivalent.contains(&value)
            && (read.stored != "entered" || ledger_after != before)
            && ((read.trained && read.steps > 0 && read.learning_steps == read.steps as u64) || (!read.trained && read.learning_steps == 0))
    } else {
        turn_ok && read.stored == "refused" && !value_was_invented(before, &ledger_after, &value)
    };
    let report = Report {
        protocol_ok,
        parameters: read.parameters,
        resident_parameters: read.resident_parameters,
        active_parameters: read.active_parameters,
        trained: read.trained,
        steps: read.steps,
        train_complete: read.train_complete,
        train_total: read.train_total,
        restores: read.restores,
        constructions: read.constructions,
        forwards: read.forwards,
        equivalent_forwards,
        credits: read.credits,
        learning_steps: read.learning_steps,
        stored: read.stored.clone(),
        equivalent: equivalent.clone(),
    };
    std::fs::write(dir.join("maslow_v0911_experience.json"), serde_json::to_string_pretty(&report)?)?;
    println!("=== LEARN v0.9.11.3 ===");
    if stored_ok {
        println!("The structural parsers miss the sentence. The gate restores the committed reader for that one read.");
    } else {
        println!("The reader ran. The reading was not stored.");
    }
    println!("  {sentence} -> {} {:?} forwards {}", read.stored, read.ids, read.forwards);
    if stored_ok {
        println!("  {query} -> {equivalent}");
    }
    println!(
        "trained {} steps {} train {}/{} restores {} constructions {} equivalent_forwards {equivalent_forwards} credits {} learning_steps {} elapsed {elapsed_ms}ms peak_rss {peak}",
        read.trained, read.steps, read.train_complete, read.train_total, read.restores, read.constructions, read.credits, read.learning_steps
    );
    if protocol_ok && stored_ok {
        println!("PASS: one unfamiliar sentence was retained. The equivalent request did not load the reader.");
        println!("This is not a claim that the retained color is true. This is not a 99.4% result.");
        Ok(())
    } else if protocol_ok {
        println!("PASS: an unsupported reading was not stored.");
        println!("This is not a claim that the retained color is true. This is not a 99.4% result.");
        Ok(())
    } else {
        println!("FAIL: the reader did not produce a grounded reading, or the equivalent request used the reader.");
        anyhow::bail!("learn protocol")
    }
}

/// Authorize, then at most one identity check, then one load. `allow_train` is the learn command.
fn read_with_gate(dir: &Path, sentence: &str, gate: &mut MaslowGate, allow_train: bool) -> Result<Unfamiliar> {
    if sentence.is_empty() || sentence.len() > MAX_NEURAL_BYTES {
        return Ok(Unfamiliar::Refused("truncated"));
    }
    if let Err(error) = gate.authorize_reader_budget() {
        if error.to_string().contains("insufficient inference budget") {
            return Ok(Unfamiliar::Refused("budget"));
        }
        return Err(error);
    }
    let inference_before = gate.remaining();
    let learning_before = gate.remaining_learning_steps();
    let Some((trained, steps, train_complete, train_total)) = prepare_reader(dir, gate, allow_train)? else {
        return Ok(Unfamiliar::Refused("unresolved"));
    };
    let path = dir.join(CHECKPOINT);
    let model = match open_reader(&path) {
        Ok(model) => model,
        Err(error) => return Err(error),
    };
    let parameters = model.parameter_count();
    if let Err(error) = gate.begin_reader(&path, parameters) {
        drop(model);
        return Err(error);
    }
    let read = match model.classify(&[sentence]) {
        Ok(read) => read,
        Err(error) => {
            drop(model);
            gate.release_language();
            return Err(anyhow::anyhow!("{error}"));
        }
    };
    let forwards = model.forward_count();
    let resident_parameters = model.parameter_count();
    let gate_resident = gate.active_language_parameters();
    drop(model);
    if gate_resident != resident_parameters {
        gate.release_language();
        anyhow::bail!("REFUSE: the gate did not account for the resident reader");
    }
    if let Err(error) = gate.charge_reader_forward() {
        gate.release_language();
        return Err(error);
    }
    let restores = gate.language_restores();
    let constructions = gate.language_constructions();
    gate.release_language();
    let active_parameters = gate.active_language_parameters();
    let ids = read[0];
    let stored = commit_reading(dir, sentence, ids)?;
    let credits = inference_before.saturating_sub(gate.remaining());
    let learning_steps = learning_before.saturating_sub(gate.remaining_learning_steps());
    Ok(Unfamiliar::Read(Reading {
        ids,
        stored,
        forwards,
        restores,
        constructions,
        credits,
        trained,
        steps,
        train_complete,
        train_total,
        parameters,
        resident_parameters,
        active_parameters,
        learning_steps,
    }))
}

/// `None` means the serve path has no committed reader and must not train.
fn prepare_reader(dir: &Path, gate: &mut MaslowGate, allow_train: bool) -> Result<Option<(bool, u32, u32, usize)>> {
    let path = dir.join(CHECKPOINT);
    let experience = dir.join(GATE_FILE);
    let partial = partial_path(&path);
    let _ = std::fs::remove_file(&partial);
    let ready = if experience.is_file() {
        gate.load_experience(&experience)?;
        path.is_file() && gate.matching_commitment(&path, TASK, CORPUS).is_ok()
    } else {
        false
    };
    if ready {
        return Ok(Some((false, 0, 0, 0)));
    }
    if !allow_train {
        return Ok(None);
    }
    gate.learning_decision(STEP_CAP as u64, STRATEGY, CORPUS)?;
    let attempt = match train(&partial, STEP_CAP) {
        Ok(attempt) => attempt,
        Err(error) => {
            let _ = std::fs::remove_file(&partial);
            return Err(error);
        }
    };
    if attempt.fault.is_some() || !attempt.fit {
        let _ = std::fs::remove_file(&partial);
        let reason = attempt.fault.clone().unwrap_or_else(|| "the reader did not fit its training family".into());
        note_failure(gate, &experience, &attempt, &reason)?;
        anyhow::bail!("{reason} after {} steps", attempt.steps);
    }
    if let Err(error) = open_reader(&partial) {
        let _ = std::fs::remove_file(&partial);
        note_failure(gate, &experience, &attempt, "the reader checkpoint did not validate")?;
        return Err(error);
    }
    let outcome = measured_outcome(&attempt, true, None);
    if let Err(error) = gate.commit_acquired(&partial, &path, &experience, outcome) {
        let _ = std::fs::remove_file(&partial);
        note_failure(gate, &experience, &attempt, "the reader checkpoint was not committed")?;
        return Err(error);
    }
    gate.spend_learning_steps(attempt.steps as u64)?;
    Ok(Some((true, attempt.steps, attempt.complete, attempt.total)))
}

pub fn run_load(dir: &Path) -> Result<()> {
    run_load_sentence(dir, EQUIVALENT)
}

pub fn run_load_sentence(dir: &Path, sentence: &str) -> Result<()> {
    let equivalent = recall(dir, sentence)?;
    let protocol_ok = structural_ids(sentence).is_some() && equivalent.starts_with("consistent entered:");
    std::fs::write(dir.join("maslow_v0911_load.json"), serde_json::to_string_pretty(&serde_json::json!({
        "protocol_ok": protocol_ok,
        "forwards": 0,
        "opened_safetensors": false,
        "equivalent": equivalent,
    }))?)?;
    println!("=== LEARN LOAD === forwards 0 opened_safetensors false");
    println!("  {sentence} -> {equivalent}");
    if protocol_ok {
        println!("PASS: the equivalent request used the ledger only.");
        Ok(())
    } else {
        println!("FAIL: the load did not answer from the retained fact.");
        anyhow::bail!("learn load")
    }
}

fn structural_sentence(dir: &Path, sentence: &str, ids: [u32; 5], before: &[u8], elapsed_ms: u128) -> Result<()> {
    let ledger = dir.join("maslow_v095_facts.json");
    let outcome = match ids[0] {
        0 => commit_structural(dir, sentence, ids)?,
        1 => recall(dir, sentence)?,
        2 => "refused".to_string(),
        _ => "refused".to_string(),
    };
    let after = std::fs::read(&ledger)?;
    let wrote = after != before;
    let protocol_ok = match ids[0] {
        0 => outcome == "entered" || outcome == "kept" || outcome == "refused",
        1 => !wrote && (outcome.starts_with("consistent") || outcome.starts_with("REFUSE")),
        2 => !wrote && outcome == "refused",
        _ => !wrote,
    };
    println!("=== LEARN v0.9.11.3 ===");
    println!("The sentence is already structural. The reader checkpoint was not opened.");
    println!("  {sentence} -> {outcome} {ids:?} forwards 0");
    println!("trained false steps 0 restores 0 constructions 0 equivalent_forwards 0 credits 0 elapsed {elapsed_ms}ms peak_rss {}", crate::measure::peak_rss_bytes().map(|bytes| bytes.to_string()).unwrap_or_else(|| "unavailable".into()));
    if protocol_ok {
        println!("PASS: a structural sentence did not load the reader.");
        println!("This is not a claim that the retained color is true. This is not a 99.4% result.");
        Ok(())
    } else {
        println!("FAIL: the structural sentence changed the ledger without an accepted assert.");
        anyhow::bail!("learn protocol")
    }
}

fn commit_structural(dir: &Path, sentence: &str, ids: [u32; 5]) -> Result<String> {
    let Some(ir) = super::super::ids_to_ir(ids) else {
        return Ok("refused".into());
    };
    match ir.op {
        Op::Assert => {
            let Some((subject, context, Some(value))) = names_from_ids(ids) else {
                return Ok("refused".into());
            };
            Ok(super::verify::enter_color(dir, subject, context, value, sentence)?.into())
        }
        Op::Query | Op::Negate => Ok("refused".into()),
    }
}

fn commit_reading(dir: &Path, sentence: &str, ids: [u32; 5]) -> Result<String> {
    let Some(ir) = super::super::ids_to_ir(ids) else {
        return Ok("refused".into());
    };
    if !supported_assertion(sentence, ids) {
        return Ok("refused".into());
    }
    match ir.op {
        Op::Assert => {
            let (subject, context, value) = names_from_ids(ids).unwrap();
            Ok(super::verify::enter_color(dir, subject, context, value.unwrap(), sentence)?.into())
        }
        Op::Query | Op::Negate => Ok("refused".into()),
    }
}

struct Attempt {
    steps: u32,
    complete: u32,
    total: usize,
    elapsed_ms: u64,
    first_accuracy: Option<f64>,
    best_accuracy: Option<f64>,
    initial_loss: Option<f64>,
    final_loss: Option<f64>,
    fit: bool,
    /// Set when a step was started and did not finish. The steps already run are still spent.
    fault: Option<String>,
}

fn measured_outcome(attempt: &Attempt, success: bool, failure: Option<&str>) -> ExtremeOutcome {
    let improvement = match (attempt.initial_loss, attempt.final_loss) {
        (Some(before), Some(after)) if attempt.steps > 0 => Some((before - after) / attempt.steps as f64),
        _ => None,
    };
    ExtremeOutcome {
        task_type: TASK.into(),
        corpus_id: CORPUS.into(),
        strategy: STRATEGY.into(),
        success,
        initial_loss: attempt.initial_loss,
        final_loss: attempt.final_loss,
        held_out_accuracy: None,
        validation_loss_before: None,
        validation_loss_after: None,
        accuracy_before: None,
        accuracy_after: None,
        improvement_per_step: improvement,
        validation_predictions: None,
        elapsed_ms: attempt.elapsed_ms,
        inference_credits_used: 0,
        learning_steps_used: attempt.steps as u64,
        checkpoint_id: None,
        note: Some(match failure {
            Some(reason) => format!("{reason}; train {}/{}", attempt.complete, attempt.total),
            None => format!("train {}/{}", attempt.complete, attempt.total),
        }),
        train_accuracy_before: attempt.first_accuracy,
        train_accuracy_after: attempt.best_accuracy,
    }
}

fn note_failure(gate: &mut MaslowGate, experience: &Path, attempt: &Attempt, reason: &str) -> Result<()> {
    gate.record_failed_reader(experience, measured_outcome(attempt, false, Some(reason)))
}

fn train(path: &Path, step_cap: u32) -> Result<Attempt> {
    train_inner(path, step_cap, None)
}

fn train_inner(path: &Path, step_cap: u32, fail_after: Option<u32>) -> Result<Attempt> {
    let samples = family();
    let mut model = TypedTransformer::with_roles(&Device::Cpu)?;
    seed_roles(&mut model, SEED)?;
    if model.parameter_count() != ROLE_PARAMS {
        anyhow::bail!("reader parameter count changed");
    }
    let mut order: Vec<usize> = (0..samples.len()).collect();
    let mut rng = StdRng::seed_from_u64(SEED);
    order.shuffle(&mut rng);
    let mut cursor = 0usize;
    let mut opt = model.optimizer(LEARNING_RATE)?;
    let mut best = 0u32;
    let mut steps = 0u32;
    let mut first_accuracy = None;
    let mut best_accuracy = None;
    let mut initial_loss = None;
    let mut final_loss = None;
    let mut fault = None;
    let started = Instant::now();
    while steps < step_cap {
        if fail_after == Some(steps) {
            fault = Some("interrupted training".into());
            break;
        }
        let mut sentences = Vec::with_capacity(BATCH);
        let mut targets = Vec::with_capacity(BATCH);
        let mut spans = Vec::with_capacity(BATCH);
        for _ in 0..BATCH {
            let sample = &samples[order[cursor % order.len()]];
            cursor += 1;
            sentences.push(sample.sentence.as_str());
            targets.push(sample.target);
            spans.push(sample.spans);
        }
        let loss = match model.loss_pointed(&sentences, &targets, &spans, LAMBDA) {
            Ok(loss) => loss,
            Err(error) => {
                steps += 1;
                fault = Some(error.to_string());
                break;
            }
        };
        let loss_value = match loss.to_scalar::<f32>() {
            Ok(value) => value as f64,
            Err(error) => {
                steps += 1;
                fault = Some(error.to_string());
                break;
            }
        };
        if initial_loss.is_none() {
            initial_loss = Some(loss_value);
        }
        if let Err(error) = model.backward(&loss, &mut opt) {
            steps += 1;
            fault = Some(error.to_string());
            break;
        }
        steps += 1;
        if steps % 5 != 0 && steps != step_cap {
            continue;
        }
        let preds = match model.classify(&samples.iter().map(|sample| sample.sentence.as_str()).collect::<Vec<_>>()) {
            Ok(preds) => preds,
            Err(error) => {
                fault = Some(error.to_string());
                break;
            }
        };
        let complete = samples.iter().zip(&preds).filter(|(sample, pred)| sample.target == **pred).count() as u32;
        let accuracy = complete as f64 / samples.len() as f64;
        if first_accuracy.is_none() {
            first_accuracy = Some(accuracy);
        }
        if complete > best {
            best = complete;
            best_accuracy = Some(accuracy);
            final_loss = Some(loss_value);
            if let Err(error) = model.save_weights(path) {
                fault = Some(error.to_string());
                break;
            }
        }
        if steps % 10 == 0 || complete == samples.len() as u32 {
            println!("  step {steps}: train {complete}/{} best {best} elapsed {:.0}s", samples.len(), started.elapsed().as_secs_f64());
        }
        if complete == samples.len() as u32 {
            break;
        }
    }
    let fit = fault.is_none() && path.is_file() && best == samples.len() as u32;
    if !fit {
        let _ = std::fs::remove_file(path);
    }
    Ok(Attempt {
        steps,
        complete: best,
        total: samples.len(),
        elapsed_ms: started.elapsed().as_millis() as u64,
        first_accuracy,
        best_accuracy,
        initial_loss,
        final_loss,
        fit,
        fault,
    })
}

fn open_reader(path: &Path) -> Result<TypedTransformer> {
    let mut model = TypedTransformer::with_roles(&Device::Cpu)?;
    model.load_weights(path).map_err(|error| anyhow::anyhow!("REFUSE: reader checkpoint is not loadable: {error}"))?;
    if model.parameter_count() != ROLE_PARAMS {
        anyhow::bail!("REFUSE: reader parameter count {} != {ROLE_PARAMS}", model.parameter_count());
    }
    let role = model.read_tensor("role_q").map_err(|error| anyhow::anyhow!("REFUSE: reader checkpoint has no role_q: {error}"))?;
    if role.dims() != [5, 64] {
        anyhow::bail!("REFUSE: role_q shape {:?} is not [5, 64]", role.dims());
    }
    for (name, rows) in [("head_op.weight", 4), ("head_entity.weight", 6), ("head_relation.weight", 2), ("head_context.weight", 5), ("head_value.weight", 10)] {
        let tensor = model.read_tensor(name).map_err(|error| anyhow::anyhow!("REFUSE: reader checkpoint is missing {name}: {error}"))?;
        let dims = tensor.dims();
        if dims.first().copied() != Some(rows) || dims.get(1).copied() != Some(64) {
            anyhow::bail!("REFUSE: {name} shape {:?} is not [{rows}, 64]", dims);
        }
    }
    Ok(model)
}

fn recall(dir: &Path, sentence: &str) -> Result<String> {
    let Some(ids) = structural_ids(sentence) else {
        return Ok("REFUSE unrecognized".into());
    };
    if super::super::ids_to_ir(ids).is_none() || ids[0] != 1 {
        return Ok("REFUSE not a query".into());
    }
    let ledger = super::verify::retained_from_bytes(&std::fs::read(dir.join("maslow_v095_facts.json"))?)?;
    let mut built = Built::new();
    let admission = admit_ids(&ledger, sentence, ids, &mut built);
    Ok(reply_built(&admission, &mut built).response)
}

fn structural_ids(sentence: &str) -> Option<[u32; 5]> {
    bind(sentence).ok().or_else(|| ordinary(sentence)).or_else(|| rust_parse(sentence))
}

fn structural_query(ids: [u32; 5]) -> Option<String> {
    let (subject, context, _) = names_from_ids(ids)?;
    let when = match context {
        "clear_day" => "day",
        "night" => "night",
        "overcast" => "clouds",
        "sunset" => "sunset",
        _ => return None,
    };
    Some(format!("what {when} {subject}"))
}

fn supported_assertion(sentence: &str, ids: [u32; 5]) -> bool {
    if sentence.len() > MAX_NEURAL_BYTES || ids[0] != 0 {
        return false;
    }
    if sentence.contains('?') {
        return false;
    }
    let words: Vec<&str> = sentence.split_whitespace().collect();
    if words.iter().any(|word| matches!(*word, "not" | "never" | "no" | "what" | "which" | "why" | "is" | "does")) {
        return false;
    }
    if !words.contains(&"appears") {
        return false;
    }
    word_supports(sentence, ids)
}

fn value_was_invented(before: &[u8], after: &[u8], value: &str) -> bool {
    if before == after || value.is_empty() {
        return false;
    }
    let before = String::from_utf8_lossy(before);
    let after = String::from_utf8_lossy(after);
    after.matches(&format!("\"{value}\"")).count() > before.matches(&format!("\"{value}\"")).count()
}

fn word_supports(sentence: &str, ids: [u32; 5]) -> bool {
    let Some((subject, context, Some(value))) = names_from_ids(ids) else {
        return false;
    };
    let when = match context {
        "clear_day" => "day",
        "night" => "night",
        "overcast" => "clouds",
        "sunset" => "sunset",
        _ => return false,
    };
    let words: Vec<&str> = sentence.split_whitespace().collect();
    words.contains(&subject) && words.contains(&when) && words.contains(&value)
}

fn family() -> Vec<Sample> {
    let mut samples = Vec::new();
    for entity in [Entity::Sky, Entity::Grass, Entity::Snow, Entity::Coal, Entity::Sun] {
        for ctx in [Ctx::ClearDay, Ctx::Sunset] {
            for value in [Value::Black, Value::Green] {
                let sentence = format!("{} appears {} by {}", entity_word(entity), color_word(value), when_word(ctx));
                let target = label_ids(Ir { op: Op::Assert, entity, ctx, value: Some(value) });
                let spans = [span(&sentence, entity_word(entity)), span(&sentence, when_word(ctx)), span(&sentence, color_word(value))];
                samples.push(Sample { sentence, target, spans });
            }
        }
    }
    samples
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

fn span(sentence: &str, word: &str) -> (usize, usize) {
    let start = sentence.find(word).unwrap_or(0);
    (start, start + word.len())
}

fn partial_path(path: &Path) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".partial");
    path.with_file_name(name)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_ledger(dir: &Path) {
        let _ = std::fs::remove_dir_all(dir);
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("maslow_v095_facts.json"), r#"{"note":"a retained value is not a verified fact; the answer key was not read","facts":{},"ignored_evidence":[]}"#).unwrap();
    }

    #[test]
    fn an_unfamiliar_sentence_is_retained_and_the_equivalent_request_is_structural() {
        assert!(structural_ids(SENTENCE).is_none());
        assert!(structural_ids(EQUIVALENT).is_some());
        assert!(family().iter().any(|sample| sample.sentence == SENTENCE));
        assert!(family().iter().all(|sample| sample.sentence.len() <= 32));
        assert!(!word_supports(SENTENCE, [0, 3, 0, 3, 1]));
        assert!(word_supports(SENTENCE, [0, 3, 0, 3, 3]));
        assert!(supported_assertion(SENTENCE, [0, 3, 0, 3, 3]));
        assert!(!supported_assertion("coal appears not black by sunset", [0, 3, 0, 3, 3]));
        assert!("coal appears not black by sunset".len() <= MAX_NEURAL_BYTES);
        assert!("coal appears black by sunset today".len() > MAX_NEURAL_BYTES);
        let dir = std::env::temp_dir().join(format!("maslow_v0911_{}", std::process::id()));
        empty_ledger(&dir);
        assert_eq!(super::super::verify::enter_color(&dir, "coal", "sunset", "black", SENTENCE).unwrap(), "entered");
        let line = recall(&dir, EQUIVALENT).unwrap();
        assert!(line.starts_with("consistent entered:"), "{line}");
        assert!(line.contains("black"), "{line}");
        let checkpoint = dir.join(CHECKPOINT);
        std::fs::write(&checkpoint, b"role_q is not a reader").unwrap();
        assert!(open_reader(&checkpoint).is_err());
        assert!(recall(&dir, EQUIVALENT).unwrap().contains("black"));
        let attempt = train(&dir.join("partial.safetensors"), 1).unwrap();
        assert!(!attempt.fit, "one step cannot fit the family");
        assert_eq!(attempt.steps, 1);
        assert!(attempt.first_accuracy.is_some());
        assert!(attempt.initial_loss.is_some());
        assert!(!dir.join("partial.safetensors").is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_committed_reader_is_authorized_and_recall_does_not_open_it() {
        let dir = std::env::temp_dir().join(format!("maslow_v09111_{}", std::process::id()));
        empty_ledger(&dir);
        let partial = dir.join("reader.partial");
        let mut model = TypedTransformer::with_roles(&Device::Cpu).unwrap();
        seed_roles(&mut model, SEED).unwrap();
        model.save_weights(&partial).unwrap();
        let parameters = open_reader(&partial).unwrap().parameter_count();
        assert_eq!(parameters, ROLE_PARAMS);
        let mut gate = MaslowGate::new(50_000);
        let outcome = ExtremeOutcome {
            task_type: TASK.into(),
            corpus_id: CORPUS.into(),
            strategy: "roles-0.50".into(),
            success: true,
            initial_loss: None,
            final_loss: None,
            held_out_accuracy: None,
            validation_loss_before: None,
            validation_loss_after: None,
            accuracy_before: Some(0.0),
            accuracy_after: Some(1.0),
            improvement_per_step: None,
            validation_predictions: None,
            elapsed_ms: 0,
            inference_credits_used: 0,
            learning_steps_used: 0,
            checkpoint_id: None,
            note: Some("train 20/20".into()),
            train_accuracy_before: None,
            train_accuracy_after: Some(1.0),
        };
        let path = dir.join(CHECKPOINT);
        gate.commit_acquired(&partial, &path, &dir.join(GATE_FILE), outcome).unwrap();
        assert!(!partial.is_file());
        gate.matching_commitment(&path, TASK, CORPUS).unwrap();
        let loaded = open_reader(&path).unwrap();
        assert_eq!(loaded.parameter_count(), ROLE_PARAMS);
        gate.begin_reader(&path, loaded.parameter_count()).unwrap();
        assert_eq!(gate.active_language_parameters(), ROLE_PARAMS);
        assert_eq!(gate.language_constructions(), 0);
        assert_eq!(gate.language_restores(), 1);
        drop(loaded);
        gate.release_language();
        assert_eq!(gate.active_language_parameters(), 0);
        std::fs::write(&path, b"role_q was replaced after the reader was released").unwrap();
        assert!(gate.matching_commitment(&path, TASK, CORPUS).is_err());
        assert_eq!(super::super::verify::enter_color(&dir, "coal", "sunset", "black", SENTENCE).unwrap(), "entered");
        let line = recall(&dir, EQUIVALENT).unwrap();
        assert!(line.contains("black"), "{line}");
        assert!(super::super::verify::enter_color(&dir, "coal", "sunset", "green", "coal appears green by sunset").unwrap() == "refused");
        let ledger = std::fs::read_to_string(dir.join("maslow_v095_facts.json")).unwrap();
        assert!(ledger.contains("\"black\""));
        assert!(!ledger.contains("\"green\""));
        let negate = label_ids(Ir { op: Op::Negate, entity: Entity::Coal, ctx: Ctx::Sunset, value: Some(Value::Green) });
        assert_eq!(commit_reading(&dir, "coal appears green by sunset", negate).unwrap(), "refused");
        let query = label_ids(Ir { op: Op::Query, entity: Entity::Coal, ctx: Ctx::Sunset, value: None });
        assert_eq!(commit_reading(&dir, "what sunset coal", query).unwrap(), "refused");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_turn_is_refused_before_the_checkpoint_is_opened() {
        let dir = std::env::temp_dir().join(format!("maslow_v09112_budget_{}", std::process::id()));
        empty_ledger(&dir);
        let checkpoint = dir.join(CHECKPOINT);
        std::fs::write(&checkpoint, b"not a reader").unwrap();
        let mut gate = MaslowGate::new(2_500);
        let outcome = read_with_gate(&dir, SENTENCE, &mut gate, true).unwrap();
        assert!(matches!(outcome, Unfamiliar::Refused("budget")));
        assert_eq!(std::fs::read(&checkpoint).unwrap(), b"not a reader");
        assert_eq!(gate.language_restores(), 0);
        assert_eq!(gate.remaining(), 2_500);
        assert_eq!(gate.remaining_learning_steps(), 0);

        let mut gate = MaslowGate::new(50_000);
        let error = read_with_gate(&dir, SENTENCE, &mut gate, true).unwrap_err();
        assert!(error.to_string().contains("insufficient learning budget"), "{error}");
        assert!(!error.to_string().contains("not loadable"), "{error}");
        assert_eq!(std::fs::read(&checkpoint).unwrap(), b"not a reader");
        assert_eq!(gate.remaining(), 50_000);
        assert_eq!(gate.language_restores(), 0);
        assert!(!dir.join(format!("{CHECKPOINT}.partial")).exists());

        let long = "coal appears black by sunset today";
        let mut gate = MaslowGate::with_learning_steps(50_000, STEP_CAP as u64);
        let outcome = read_with_gate(&dir, long, &mut gate, true).unwrap();
        assert!(matches!(outcome, Unfamiliar::Refused("truncated")));
        assert_eq!(gate.remaining(), 50_000);
        assert_eq!(std::fs::read(&checkpoint).unwrap(), b"not a reader");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_acquisition_path_trains_once_and_a_bad_reading_is_not_stored() {
        let dir = std::env::temp_dir().join(format!("maslow_v09112_path_{}", std::process::id()));
        empty_ledger(&dir);
        run(&dir).unwrap();
        let saved: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("maslow_v0911_experience.json")).unwrap()).unwrap();
        assert_eq!(saved["protocol_ok"], true);
        assert_eq!(saved["credits"], READER_TURN_CREDITS);
        assert_eq!(saved["restores"], 1);
        assert_eq!(saved["constructions"], 0);
        assert_eq!(saved["forwards"], 1);
        assert_eq!(saved["equivalent_forwards"], 0);
        assert!(saved["learning_steps"].as_u64().unwrap_or(0) > 0);
        assert_eq!(saved["active_parameters"], 0);
        assert_eq!(saved["resident_parameters"], ROLE_PARAMS);
        let gate_file: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(dir.join(GATE_FILE)).unwrap()).unwrap();
        let trained = gate_file.iter().rev().find(|row| row["task_type"] == "reader_training").unwrap();
        assert_eq!(trained["success"], true);
        assert!(trained["elapsed_ms"].as_u64().unwrap_or(0) > 0);
        assert!(trained["train_accuracy_before"].as_f64().is_some());
        assert!(trained["initial_loss"].as_f64().is_some());
        assert!(trained["accuracy_before"].is_null());
        assert!(trained["validation_loss_before"].is_null());
        assert_eq!(trained["train_accuracy_after"].as_f64().unwrap(), 1.0);
        assert!(trained["learning_steps_used"].as_u64().unwrap_or(0) > 0);
        let ledger = std::fs::read(dir.join("maslow_v095_facts.json")).unwrap();
        run_sentence(&dir, "coal appears not black by sunset").unwrap();
        let after = std::fs::read(dir.join("maslow_v095_facts.json")).unwrap();
        assert_eq!(ledger, after);
        let saved: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("maslow_v0911_experience.json")).unwrap()).unwrap();
        assert_eq!(saved["protocol_ok"], true);
        assert_eq!(saved["stored"], "refused");
        assert_eq!(saved["credits"], READER_TURN_CREDITS);
        assert_eq!(saved["trained"], false);
        assert_eq!(saved["learning_steps"], 0);
        assert_eq!(super::super::serve::sentence(&dir, "what sunset coal").unwrap().starts_with("consistent entered:"), true);
        assert_eq!(super::super::serve::sentence(&dir, "why is the sky blue").unwrap(), "REFUSE unsupported");
        assert_eq!(std::fs::read(dir.join("maslow_v095_facts.json")).unwrap(), ledger);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_failed_attempt_is_spent_and_the_same_strategy_is_not_repeated() {
        let dir = std::env::temp_dir().join(format!("maslow_v09113_fail_{}", std::process::id()));
        empty_ledger(&dir);
        let partial = dir.join("partial.safetensors");
        let attempt = train(&partial, 1).unwrap();
        assert!(!attempt.fit);
        assert_eq!(attempt.steps, 1);
        assert!(attempt.initial_loss.is_some());
        let mut gate = MaslowGate::with_learning_steps(50_000, 10);
        let experience = dir.join(GATE_FILE);
        note_failure(&mut gate, &experience, &attempt, "the reader did not fit its training family").unwrap();
        assert_eq!(gate.remaining_learning_steps(), 9);
        assert!(!dir.join(CHECKPOINT).is_file());
        assert!(!partial.is_file());
        let error = gate.learning_decision(1, STRATEGY, CORPUS).unwrap_err();
        assert!(error.to_string().contains("previous training failed"), "{error}");
        let mut restarted = MaslowGate::with_learning_steps(50_000, STEP_CAP as u64);
        restarted.load_experience(&experience).unwrap();
        let error = restarted.learning_decision(STEP_CAP as u64, STRATEGY, CORPUS).unwrap_err();
        assert!(error.to_string().contains("previous training failed"), "{error}");
        let saved: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(&experience).unwrap()).unwrap();
        assert_eq!(saved[0]["success"], false);
        assert_eq!(saved[0]["task_type"], "reader_training");
        assert_eq!(saved[0]["learning_steps_used"], 1);
        assert!(saved[0]["checkpoint_id"].is_null());
        assert!(saved[0]["train_accuracy_before"].as_f64().is_some() || saved[0]["initial_loss"].as_f64().is_some());
        assert!(saved[0]["accuracy_before"].is_null());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_interrupted_attempt_spends_the_steps_it_ran() {
        let dir = std::env::temp_dir().join(format!("maslow_v0912_interrupt_{}", std::process::id()));
        empty_ledger(&dir);
        let partial = dir.join("partial.safetensors");
        let attempt = train_inner(&partial, 8, Some(1)).unwrap();
        assert_eq!(attempt.steps, 1);
        assert!(attempt.fault.as_deref() == Some("interrupted training"));
        assert!(!attempt.fit);
        assert!(!partial.is_file());
        let mut gate = MaslowGate::with_learning_steps(50_000, 10);
        note_failure(&mut gate, &dir.join(GATE_FILE), &attempt, attempt.fault.as_deref().unwrap()).unwrap();
        assert_eq!(gate.remaining_learning_steps(), 9);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_later_failure_does_not_hide_an_earlier_checkpoint() {
        let dir = std::env::temp_dir().join(format!("maslow_v0912_keep_{}", std::process::id()));
        empty_ledger(&dir);
        let partial = dir.join("reader.partial");
        let mut model = TypedTransformer::with_roles(&Device::Cpu).unwrap();
        seed_roles(&mut model, SEED).unwrap();
        model.save_weights(&partial).unwrap();
        let mut gate = MaslowGate::with_learning_steps(50_000, 4);
        let outcome = ExtremeOutcome {
            task_type: TASK.into(),
            corpus_id: CORPUS.into(),
            strategy: STRATEGY.into(),
            success: true,
            initial_loss: None,
            final_loss: None,
            held_out_accuracy: None,
            validation_loss_before: None,
            validation_loss_after: None,
            accuracy_before: None,
            accuracy_after: None,
            improvement_per_step: None,
            validation_predictions: None,
            elapsed_ms: 1,
            inference_credits_used: 0,
            learning_steps_used: 1,
            checkpoint_id: None,
            note: Some("train 20/20".into()),
            train_accuracy_before: Some(0.4),
            train_accuracy_after: Some(1.0),
        };
        let path = dir.join(CHECKPOINT);
        let experience = dir.join(GATE_FILE);
        gate.commit_acquired(&partial, &path, &experience, outcome).unwrap();
        let failed = ExtremeOutcome {
            task_type: TASK.into(),
            corpus_id: CORPUS.into(),
            strategy: STRATEGY.into(),
            success: false,
            initial_loss: Some(1.0),
            final_loss: None,
            held_out_accuracy: None,
            validation_loss_before: None,
            validation_loss_after: None,
            accuracy_before: None,
            accuracy_after: None,
            improvement_per_step: None,
            validation_predictions: None,
            elapsed_ms: 1,
            inference_credits_used: 0,
            learning_steps_used: 2,
            checkpoint_id: None,
            note: Some("interrupted training".into()),
            train_accuracy_before: None,
            train_accuracy_after: None,
        };
        gate.record_failed_reader(&experience, failed).unwrap();
        assert_eq!(gate.remaining_learning_steps(), 2);
        gate.matching_commitment(&path, TASK, CORPUS).unwrap();
        let error = gate.learning_decision(1, STRATEGY, CORPUS).unwrap_err();
        assert!(error.to_string().contains("previous training failed"), "{error}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_structural_assertion_uses_serve_admission_and_a_negation_does_not_write() {
        let dir = std::env::temp_dir().join(format!("maslow_v09113_admit_{}", std::process::id()));
        empty_ledger(&dir);
        let sentence = "day grass is green";
        let ids = structural_ids(sentence).unwrap();
        assert_eq!(ids[0], 0);
        assert!(!supported_assertion(sentence, ids));
        run_sentence(&dir, sentence).unwrap();
        let ledger = std::fs::read(dir.join("maslow_v095_facts.json")).unwrap();
        assert!(std::str::from_utf8(&ledger).unwrap().contains("\"green\""));
        let recalled = super::super::serve::sentence(&dir, "what day grass").unwrap();
        assert!(recalled.starts_with("consistent entered:"), "{recalled}");
        assert!(recalled.contains("green"), "{recalled}");
        run_sentence(&dir, "day grass is not blue").unwrap();
        assert_eq!(std::fs::read(dir.join("maslow_v095_facts.json")).unwrap(), ledger);
        assert!(!dir.join(CHECKPOINT).is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
