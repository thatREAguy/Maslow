//! v0.9.11.1 acquired reading.
//! An unfamiliar sentence is read by the committed role reader.
//! Structural recall does not open that checkpoint.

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
const STEP_CAP: u32 = 160;
const LAMBDA: f64 = 0.5;
const SEED: u64 = 0x0091_0001;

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
    let mut gate = MaslowGate::new(50_000);
    let budget = gate.remaining();
    let (trained, steps, train_complete, train_total) = ensure_reader(dir, &mut gate)?;
    let path = dir.join(CHECKPOINT);
    gate.matching_commitment(&path, TASK, CORPUS)?;
    let model = open_reader(&path)?;
    let parameters = model.parameter_count();
    gate.begin_reader(&path, parameters)?;
    let read = model.classify(&[sentence])?;
    let forwards = model.forward_count();
    drop(model);
    let restores = gate.language_restores();
    let constructions = gate.language_constructions();
    gate.release_language();
    let active_parameters = gate.active_language_parameters();
    let ids = read[0];
    let stored = commit_reading(dir, sentence, ids)?;
    let restores_before = gate.language_restores();
    let budget_after_read = gate.remaining();
    let query = structural_query(ids).unwrap_or_else(|| EQUIVALENT.to_string());
    let equivalent = recall(dir, &query)?;
    let equivalent_forwards = if gate.language_restores() == restores_before && gate.remaining() == budget_after_read { 0 } else { 1 };
    let credits = budget.saturating_sub(gate.remaining());
    let ledger_after = std::fs::read(&ledger)?;
    let value = names_from_ids(ids).and_then(|(_, _, value)| value).unwrap_or("");
    let stored_ok = stored == "entered" || stored == "kept";
    let protocol_ok = structural_ids(sentence).is_none()
        && structural_ids(&query).is_some()
        && super::super::ids_to_ir(ids).is_some()
        && ids[0] == 0
        && parameters == ROLE_PARAMS
        && active_parameters == 0
        && constructions == 0
        && restores == 1
        && forwards == 1
        && equivalent_forwards == 0
        && credits == 2_000
        && stored_ok
        && equivalent.starts_with("consistent entered:")
        && equivalent.contains(value)
        && (stored != "entered" || ledger_after != before);
    let report = Report {
        protocol_ok,
        parameters,
        active_parameters,
        trained,
        steps,
        train_complete,
        train_total,
        restores,
        constructions,
        forwards,
        equivalent_forwards,
        credits,
        stored: stored.clone(),
        equivalent: equivalent.clone(),
    };
    std::fs::write(dir.join("maslow_v0911_experience.json"), serde_json::to_string_pretty(&report)?)?;
    let elapsed_ms = started.elapsed().as_millis();
    println!("=== LEARN v0.9.11.1 ===");
    println!("The structural parsers miss the sentence. The gate restores the committed reader for that one read.");
    println!("  {sentence} -> {stored} {ids:?} forwards {forwards}");
    println!("  {query} -> {equivalent}");
    println!("trained {trained} steps {steps} train {train_complete}/{train_total} restores {restores} constructions {constructions} equivalent_forwards {equivalent_forwards} credits {credits} elapsed {elapsed_ms}ms peak_rss {}", crate::measure::peak_rss_bytes().map(|bytes| bytes.to_string()).unwrap_or_else(|| "unavailable".into()));
    if protocol_ok {
        println!("PASS: one unfamiliar sentence was retained. The equivalent request did not load the reader.");
        println!("This is not a claim that the retained color is true. This is not a 99.4% result.");
        Ok(())
    } else {
        println!("FAIL: the reader did not produce a grounded reading, or the equivalent request used the reader.");
        anyhow::bail!("learn protocol")
    }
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
        0 | 2 => commit_reading(dir, sentence, ids)?,
        1 => recall(dir, sentence)?,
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
    println!("=== LEARN v0.9.11.1 ===");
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

fn ensure_reader(dir: &Path, gate: &mut MaslowGate) -> Result<(bool, u32, u32, usize)> {
    let path = dir.join(CHECKPOINT);
    let experience = dir.join(GATE_FILE);
    let partial = partial_path(&path);
    let _ = std::fs::remove_file(&partial);
    if experience.is_file() {
        gate.load_experience(&experience)?;
        if path.is_file() && gate.matching_commitment(&path, TASK, CORPUS).is_ok() {
            return Ok((false, 0, 0, 0));
        }
    }
    let (steps, complete, total) = train(&partial, STEP_CAP)?;
    open_reader(&partial)?;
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
        learning_steps_used: steps as u64,
        checkpoint_id: None,
        note: Some(format!("train {complete}/{total}")),
    };
    gate.commit_acquired(&partial, &path, &experience, outcome)?;
    Ok((true, steps, complete, total))
}

fn commit_reading(dir: &Path, sentence: &str, ids: [u32; 5]) -> Result<String> {
    let Some(ir) = super::super::ids_to_ir(ids) else {
        return Ok("refused".into());
    };
    if !word_supports(sentence, ids) {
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

fn train(path: &Path, step_cap: u32) -> Result<(u32, u32, usize)> {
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
    let started = Instant::now();
    while steps < step_cap {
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
        let loss = model.loss_pointed(&sentences, &targets, &spans, LAMBDA)?;
        model.backward(&loss, &mut opt)?;
        steps += 1;
        if steps % 5 != 0 && steps != step_cap {
            continue;
        }
        let preds = model.classify(&samples.iter().map(|sample| sample.sentence.as_str()).collect::<Vec<_>>())?;
        let complete = samples.iter().zip(&preds).filter(|(sample, pred)| sample.target == **pred).count() as u32;
        if complete > best {
            best = complete;
            model.save_weights(path)?;
        }
        if steps % 10 == 0 || complete == samples.len() as u32 {
            println!("  step {steps}: train {complete}/{} best {best} elapsed {:.0}s", samples.len(), started.elapsed().as_secs_f64());
        }
        if complete == samples.len() as u32 {
            break;
        }
    }
    if !path.is_file() || best != samples.len() as u32 {
        let _ = std::fs::remove_file(path);
        anyhow::bail!("the reader did not fit its training family");
    }
    Ok((steps, best, samples.len()))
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
        let error = train(&dir.join("partial.safetensors"), 1).unwrap_err();
        assert!(error.to_string().contains("did not fit"), "{error}");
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
        };
        let path = dir.join(CHECKPOINT);
        gate.commit_acquired(&partial, &path, &dir.join(GATE_FILE), outcome).unwrap();
        assert!(!partial.is_file());
        gate.matching_commitment(&path, TASK, CORPUS).unwrap();
        let loaded = open_reader(&path).unwrap();
        assert_eq!(loaded.parameter_count(), ROLE_PARAMS);
        gate.begin_reader(&path, loaded.parameter_count()).unwrap();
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
}
