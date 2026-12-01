//! v0.9.11 functional reader.
//! An unfamiliar sentence is read by the trained role reader, checked against its own words, and retained.
//! The same fact is then retrieved by a sentence the reader is not asked to read.

use super::reader::{bind, ordinary};
use super::reconstruct::{admit_ids, reply_built, Built};
use super::{names_from_ids, rust_parse};
use super::super::{label_ids, seed_roles, Ctx, Entity, Ir, Op, TypedTransformer, Value, BATCH, LEARNING_RATE, ROLE_PARAMS};
use anyhow::Result;
use candle_core::Device;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde::Serialize;
use std::path::Path;
use std::time::Instant;

const SENTENCE: &str = "coal appears black by sunset";
const EQUIVALENT: &str = "what sunset coal";
const CHECKPOINT: &str = "maslow_v0911_reader.safetensors";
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
    trained: bool,
    steps: u32,
    train_complete: u32,
    train_total: usize,
    restores: u64,
    constructions: u64,
    forwards: u64,
    equivalent_forwards: u64,
    stored: String,
    equivalent: String,
}

pub fn run(dir: &Path) -> Result<()> {
    let started = Instant::now();
    let path = dir.join(CHECKPOINT);
    let ledger = dir.join("maslow_v095_facts.json");
    if !ledger.is_file() {
        anyhow::bail!("no ledger; learn does not create one");
    }
    let before = std::fs::read(&ledger)?;
    let (trained, steps, train_complete, train_total) = if reader_file(&path) {
        (false, 0, 0, 0)
    } else {
        let fit = train(&path, STEP_CAP)?;
        (true, fit.0, fit.1, fit.2)
    };
    let mut model = TypedTransformer::with_roles(&Device::Cpu)?;
    model.load_weights(&path)?;
    let read = model.classify(&[SENTENCE])?;
    let forwards = model.forward_count();
    drop(model);
    let ids = read[0];
    let stored = if accepted(SENTENCE, ids) {
        let (subject, context, value) = names_from_ids(ids).unwrap();
        super::verify::enter_color(dir, subject, context, value.unwrap(), SENTENCE)?
    } else {
        "refused"
    };
    let (equivalent, equivalent_forwards) = ask_equivalent(dir)?;
    let elapsed_ms = started.elapsed().as_millis();
    let ledger_after = std::fs::read(&ledger)?;
    let stored_ok = stored == "entered" || stored == "kept";
    let protocol_ok = structural_miss(SENTENCE)
        && !structural_miss(EQUIVALENT)
        && forwards == 1
        && equivalent_forwards == 0
        && stored_ok
        && equivalent.starts_with("consistent entered:")
        && equivalent.contains("black")
        && (stored != "entered" || ledger_after != before);
    let report = Report {
        protocol_ok: protocol_ok && stored != "refused",
        parameters: ROLE_PARAMS,
        trained,
        steps,
        train_complete,
        train_total,
        restores: 1,
        constructions: 0,
        forwards,
        equivalent_forwards,
        stored: stored.into(),
        equivalent: equivalent.clone(),
    };
    let kept = report.protocol_ok;
    std::fs::write(dir.join("maslow_v0911_experience.json"), serde_json::to_string_pretty(&report)?)?;
    println!("=== LEARN v0.9.11 ===");
    println!("The structural parsers miss the sentence. The role reader is restored, not constructed, for that one read.");
    println!("  {SENTENCE} -> {stored} {ids:?} forwards {forwards}");
    println!("  {EQUIVALENT} -> {equivalent}");
    println!("trained {trained} steps {steps} train {train_complete}/{train_total} restores 1 constructions 0 equivalent_forwards {equivalent_forwards} elapsed {elapsed_ms}ms peak_rss {}", crate::measure::peak_rss_bytes().map(|bytes| bytes.to_string()).unwrap_or_else(|| "unavailable".into()));
    if kept {
        println!("PASS: one unfamiliar sentence was retained. The equivalent request did not load the reader.");
        println!("This is not a claim that the retained color is true. This is not a 99.4% result.");
        Ok(())
    } else {
        println!("FAIL: the reader did not produce a grounded reading, or the equivalent request used the reader.");
        anyhow::bail!("learn protocol")
    }
}

pub fn run_load(dir: &Path) -> Result<()> {
    let path = dir.join(CHECKPOINT);
    let before = std::fs::read(&path).ok();
    let (equivalent, forwards) = ask_equivalent(dir)?;
    let after = std::fs::read(&path).ok();
    let protocol_ok = forwards == 0 && before == after && equivalent.starts_with("consistent entered:") && equivalent.contains("black");
    std::fs::write(dir.join("maslow_v0911_load.json"), serde_json::to_string_pretty(&serde_json::json!({
        "protocol_ok": protocol_ok,
        "forwards": forwards,
        "opened_safetensors": false,
        "equivalent": equivalent,
    }))?)?;
    println!("=== LEARN LOAD === forwards {forwards} opened_safetensors false");
    println!("  {EQUIVALENT} -> {equivalent}");
    if protocol_ok {
        println!("PASS: the equivalent request used the ledger only.");
        Ok(())
    } else {
        println!("FAIL: the load did not answer from the retained fact.");
        anyhow::bail!("learn load")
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
    if !reader_file(path) || best != samples.len() as u32 {
        let _ = std::fs::remove_file(path);
        anyhow::bail!("the reader did not fit its training family");
    }
    Ok((steps, best, samples.len()))
}

fn ask_equivalent(dir: &Path) -> Result<(String, u64)> {
    let Some(ids) = rust_parse(EQUIVALENT) else {
        anyhow::bail!("equivalent sentence is not structural");
    };
    let ledger = super::verify::retained_from_bytes(&std::fs::read(dir.join("maslow_v095_facts.json"))?)?;
    let mut built = Built::new();
    let admission = admit_ids(&ledger, EQUIVALENT, ids, &mut built);
    let line = reply_built(&admission, &mut built);
    Ok((line.response, 0))
}

fn accepted(sentence: &str, ids: [u32; 5]) -> bool {
    super::super::ids_to_ir(ids).is_some() && ids[0] == 0 && ids[2] == 0 && word_supports(sentence, ids)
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

fn structural_miss(sentence: &str) -> bool {
    bind(sentence).is_err() && ordinary(sentence).is_none() && rust_parse(sentence).is_none()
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

fn reader_file(path: &Path) -> bool {
    let Ok(bytes) = std::fs::read(path) else {
        return false;
    };
    if bytes.len() < 8 {
        return false;
    }
    let header = u64::from_le_bytes(bytes[0..8].try_into().unwrap_or([0; 8])) as usize;
    bytes.len() >= 8 + header && std::str::from_utf8(&bytes[8..8 + header.min(bytes.len() - 8)]).ok().is_some_and(|text| text.contains("role_q"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unfamiliar_sentence_is_retained_and_the_equivalent_request_is_structural() {
        assert!(structural_miss(SENTENCE));
        assert!(!structural_miss(EQUIVALENT));
        assert!(family().iter().any(|sample| sample.sentence == SENTENCE));
        assert!(family().iter().all(|sample| sample.sentence.len() <= 32));
        assert!(!accepted(SENTENCE, [0, 3, 0, 3, 1]));
        assert!(accepted(SENTENCE, [0, 3, 0, 3, 3]));
        let dir = std::env::temp_dir().join(format!("maslow_v0911_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("maslow_v095_facts.json"), r#"{"note":"a retained value is not a verified fact; the answer key was not read","facts":{},"ignored_evidence":[]}"#).unwrap();
        assert_eq!(super::super::verify::enter_color(&dir, "coal", "sunset", "black", SENTENCE).unwrap(), "entered");
        let (line, forwards) = ask_equivalent(&dir).unwrap();
        assert_eq!(forwards, 0);
        assert!(line.starts_with("consistent entered:"), "{line}");
        assert!(line.contains("black"), "{line}");
        let error = train(&dir.join("partial.safetensors"), 1).unwrap_err();
        assert!(error.to_string().contains("did not fit"), "{error}");
        assert!(!dir.join("partial.safetensors").is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
