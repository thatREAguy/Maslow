//! v0.10.31 shape index and corrective cycle.
//! A neural proposal is stored first. A supplied correction revises it when the fields differ.
//! Confirm, correct, withhold, and revoke are separate. Matching looks up one grammatical shape.
//! The reader is not replaced and its parameter count is not increased.

use crate::compiler::trace_split;
use crate::consolidate::Index;
use crate::foundation::LEADING_PARAMETERS;
use crate::gate::MaslowGate;
use crate::ground::{Exposure, Ground};
use crate::measure;
use crate::unify;
use anyhow::Result;
use std::path::{Path, PathBuf};
use std::time::Instant;

const FILE: &str = "maslow_shape_lexicon.txt";
const OPEN_COST: u64 = 4_000;
const BANDS: [(usize, usize); 3] = [(10, 100), (100, 1_000), (1_000, 10_000)];
const WORDS: [&str; 10] = ["by", "during", "when", "if", "of", "in", "on", "with", "and", "how"];
const NEURAL: [(&str, &str, &str); 3] = [
    ("is the lamp not hot", "lamp", "hot"),
    ("is the pine not warm", "pine", "warm"),
    ("is the ember not red", "ember", "red"),
];
const WITHHOLD: &str = "during the coal is not black";
const INJECTED: &str = "quartz is not blue";

pub fn run(dir: &Path) -> Result<()> {
    let before = snapshot(dir);
    let ordinary = dir.join("maslow_v1030b_ordinary.safetensors");
    let readers = hierarchical(dir)?;
    if !ordinary.is_file() {
        anyhow::bail!("the ordinary backbone is missing; run ordinary first");
    }
    let (seed, reader) = readers.iter().find(|(seed, _)| *seed == 9101).unwrap_or(&readers[0]);
    let mut ground = prepared();
    let mut index = Index::from_ground(&ground);
    let facts = ground.facts();
    println!("=== SHAPE v0.10.31 ===");
    println!("Leading reader v0.9.4.7 parameters {LEADING_PARAMETERS}. Neural parameters added: 0. Seed {seed}.");
    println!("A proposal is stored before it is corrected. apply looks up one shape. The catalog is not walked.");
    let mut held = true;
    let known = unify::serve_with(&ground, &index, "what is lamp at dawn");
    let denied = unify::serve_with(&ground, &index, "what is v00000 at dawn");
    let absent = unify::serve_with(&ground, &index, "what is lamp at frost");
    println!(
        "structural known {} contradicted {} missing {}.",
        known.path == "parser" && known.surface == "lamp is hot at dawn",
        denied.path == "parser" && denied.decision == "refused",
        absent.path == "parser" && absent.decision == "missing"
    );
    if known.surface != "lamp is hot at dawn" || denied.decision != "refused" || absent.decision != "missing" {
        held = false;
    }
    let injected_proposed = fields("question", "positive", "quartz", "", "query", "blue");
    let injected_supplied = fields("question", "negative", "quartz", "", "query", "blue");
    let injected = decide(&mut ground, &mut index, INJECTED, &injected_proposed, Some(&injected_supplied));
    let injected_held = ground.held(INJECTED);
    let injected_ok = injected == "corrected"
        && injected_held.as_ref().is_some_and(|kept| kept.standing == "consistent" && kept.polarity == "negative" && kept.proposed_polarity == "positive" && kept.entity == "quartz");
    println!("injected wrong proposed question/positive/quartz entity quartz outcome blue supplied question/negative corrected {injected_ok}.");
    if !injected_ok || ground.facts() != facts {
        held = false;
    }
    let mut gate = MaslowGate::new(1_000 + OPEN_COST * (NEURAL.len() as u64 + 1));
    let mut opens = 0u64;
    let mut forwards = 0u64;
    let mut corrected = 0usize;
    let mut confirmed = 0usize;
    for (sentence, entity, outcome) in NEURAL {
        let read = turn(&mut gate, &ordinary, reader, &ground, &index, sentence)?;
        if read.opened {
            opens += 1;
            forwards += read.forwards;
        } else {
            held = false;
        }
        let proposed = fields(&read.mode, &read.polarity, &read.entity, &read.context, "", &read.outcome);
        let supplied = fields("question", "negative", entity, "", "query", outcome);
        let action = decide(&mut ground, &mut index, sentence, &proposed, Some(&supplied));
        if action == "corrected" {
            corrected += 1;
        } else if action == "confirmed" {
            confirmed += 1;
        } else {
            held = false;
        }
        let kept = ground.held(sentence);
        let proposal_kept = kept.as_ref().is_some_and(|item| item.proposed_mode == read.mode && item.proposed_polarity == read.polarity);
        let stored_correction = kept.as_ref().is_some_and(|item| item.standing == "consistent" && item.mode == "question" && item.polarity == "negative" && item.entity == entity && item.outcome == outcome);
        let neural_not_kept = kept.as_ref().is_some_and(|item| {
            action == "confirmed"
                || item.mode != read.mode
                || item.polarity != read.polarity
                || item.entity != read.entity
                || item.context != read.context
                || item.outcome != read.outcome
        });
        println!(
            "neural {sentence} proposed {}/{} entity {} context {} outcome {} supplied question/negative entity {entity} outcome {outcome} {action}.",
            read.mode, read.polarity, read.entity, read.context, read.outcome
        );
        if !proposal_kept || !stored_correction || !neural_not_kept || read.active != 0 {
            held = false;
        }
    }
    let withheld = turn(&mut gate, &ordinary, reader, &ground, &index, WITHHOLD)?;
    if withheld.opened {
        opens += 1;
        forwards += withheld.forwards;
    } else {
        held = false;
    }
    let withheld_proposal = fields(&withheld.mode, &withheld.polarity, &withheld.entity, &withheld.context, "", &withheld.outcome);
    let withheld_action = decide(&mut ground, &mut index, WITHHOLD, &withheld_proposal, None);
    let withheld_ok = withheld_action == "withheld" && ground.held(WITHHOLD).is_some_and(|item| item.standing == "unverified") && index.bucket(&ground, WITHHOLD) == 0;
    println!(
        "withheld {WITHHOLD} proposed {}/{} entity {} outcome {} standing unverified {withheld_ok}.",
        withheld.mode, withheld.polarity, withheld.entity, withheld.outcome
    );
    let frame = unify::serve_with(&ground, &index, "is the bell not blue");
    let frame_ok = frame.path == "frame" && frame.mode == "question" && frame.polarity == "negative" && frame.entity == "bell" && frame.outcome == "blue" && frame.decision == "missing" && index.bucket(&ground, "is the bell not blue") == 1;
    println!("equivalent frame before revoke {frame_ok}. neural opens {opens} forwards {forwards}. confirmed {confirmed} corrected {corrected}.");
    let revoked = withdraw(&mut ground, &mut index, NEURAL[0].0);
    let after = unify::serve_with(&ground, &index, "is the bell not blue");
    let dropped = revoked && after.path != "frame" && index.bucket(&ground, "is the bell not blue") == 0 && ground.held(NEURAL[0].0).is_some_and(|item| item.standing != "consistent");
    println!("revoked one witness. frame dropped {dropped}.");
    let refused = turn(&mut gate, &ordinary, reader, &ground, &index, "the lamp hot is")?;
    println!("next open refused before load: {}. model opened: {}.", refused.refused, refused.loaded);
    if !withheld_ok || !frame_ok || !dropped || !refused.refused || refused.loaded || refused.opened || ground.facts() != facts {
        held = false;
    }
    let mut previous_query = 0u128;
    for (patterns, exposures) in BANDS {
        let started = Instant::now();
        let (added_confirmed, added_corrected) = plant_band(&mut ground, &mut index, patterns);
        let index_us = started.elapsed().as_micros();
        let query = line(0, 99);
        let queries = time_queries(&ground, &index, &query.0, 1_000);
        let bound = unify::serve_with(&ground, &index, &query.0);
        let bucket = index.bucket(&ground, &query.0);
        let ratio = if previous_query == 0 { 100 } else { queries.saturating_mul(100) / previous_query.max(1) };
        let band_ok = index.len() == patterns && bucket == 1 && bound.path == "frame" && bound.entity == "e7" && bound.outcome == "a7" && bound.decision == "missing" && added_confirmed > 0 && added_corrected > 0;
        println!(
            "{patterns} patterns exposures {exposures} index us {index_us} query ns {queries} ratio pct {ratio} bucket {bucket} catalog {} bound {} confirmed {added_confirmed} corrected {added_corrected}",
            index.len(),
            bound.path == "frame" && bound.entity == "e7"
        );
        if !band_ok || ground.facts() != facts {
            held = false;
        }
        previous_query = queries;
    }
    let odd = line(0, 1);
    let odd_held = ground.held(&odd.0);
    let odd_ok = odd_held.as_ref().is_some_and(|item| item.standing == "consistent" && item.entity == "e1" && item.proposed_polarity != item.polarity);
    let withdrawn = withdraw(&mut ground, &mut index, &line(0, 0).0);
    let support_left = index.len() == 1_000 && index.bucket(&ground, &line(0, 99).0) == 1;
    println!("scale proposal revised {odd_ok}. one exposure revoked {withdrawn}. pattern kept {support_left}.");
    if !odd_ok || !withdrawn || !support_left {
        held = false;
    }
    ground.save(&dir.join(FILE))?;
    let after_files = snapshot(dir);
    if before != after_files {
        anyhow::bail!("shape changed a preserved candidate");
    }
    if !held {
        anyhow::bail!("the shape read did not hold");
    }
    let peak = measure::peak_rss_bytes().unwrap_or(0);
    println!("ledger bytes {}. peak rss {peak}. Peak rss is the process, not the pattern list.", std::fs::metadata(dir.join(FILE)).map(|meta| meta.len()).unwrap_or(0));
    println!("promoted: false.");
    println!("PASS: the shape protocol held. A correction is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let path = dir.join(FILE);
    if !path.is_file() {
        anyhow::bail!("the shape lexicon is missing; run shape first");
    }
    let ground = Ground::load(&path)?;
    let index = Index::from_ground(&ground);
    println!("=== SHAPE RELOAD v0.10.31 ===");
    println!("Checkpoint loaded: false. Neural opens 0.");
    let known = unify::serve_with(&ground, &index, "what is lamp at dawn");
    let denied = unify::serve_with(&ground, &index, "what is v00000 at dawn");
    let injected = ground.held(INJECTED);
    let injected_ok = injected.as_ref().is_some_and(|item| item.standing == "consistent" && item.polarity == "negative" && item.proposed_polarity == "positive");
    let withheld_ok = ground.held(WITHHOLD).is_some_and(|item| item.standing == "unverified");
    let revoked_ok = ground.held(NEURAL[0].0).is_some_and(|item| item.standing != "consistent");
    let query = line(0, 99);
    let bound = unify::serve_with(&ground, &index, &query.0);
    let bucket = index.bucket(&ground, &query.0);
    println!(
        "known {} contradicted {} injected corrected {injected_ok} withheld {withheld_ok} revoked {revoked_ok} bucket {bucket} catalog {} bound {}.",
        known.surface == "lamp is hot at dawn",
        denied.decision == "refused",
        index.len(),
        bound.entity == "e7" && bound.outcome == "a7" && bound.path == "frame"
    );
    if known.surface != "lamp is hot at dawn" || denied.decision != "refused" || !injected_ok || !withheld_ok || !revoked_ok || bucket != 1 || index.len() != 1_000 || bound.entity != "e7" {
        anyhow::bail!("the shape lexicon did not survive");
    }
    println!("PASS: the shape index reloaded without the reader.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

#[derive(Clone)]
struct Fields {
    mode: String,
    polarity: String,
    entity: String,
    context: String,
    relation: String,
    outcome: String,
}

fn fields(mode: &str, polarity: &str, entity: &str, context: &str, relation: &str, outcome: &str) -> Fields {
    Fields {
        mode: mode.into(),
        polarity: polarity.into(),
        entity: entity.into(),
        context: context.into(),
        relation: relation.into(),
        outcome: outcome.into(),
    }
}

fn same_neural(proposed: &Fields, supplied: &Fields) -> bool {
    proposed.mode == supplied.mode && proposed.polarity == supplied.polarity && proposed.entity == supplied.entity && proposed.context == supplied.context && proposed.outcome == supplied.outcome
}

fn decide(ground: &mut Ground, index: &mut Index, sentence: &str, proposed: &Fields, supplied: Option<&Fields>) -> &'static str {
    let relation = supplied.map(|item| item.relation.as_str()).unwrap_or("");
    if ground.propose_reading(sentence, &proposed.mode, &proposed.polarity, &proposed.entity, &proposed.context, relation, &proposed.outcome) != "unverified" {
        return "failed";
    }
    let Some(held) = ground.held(sentence) else { return "failed" };
    if held.proposed_mode != proposed.mode || held.proposed_polarity != proposed.polarity || held.entity != proposed.entity || held.outcome != proposed.outcome || held.standing != "unverified" {
        return "failed";
    }
    let Some(supplied) = supplied else { return "withheld" };
    let matched = same_neural(proposed, supplied);
    if !matched && ground.correct_reading(sentence, &supplied.mode, &supplied.polarity, &supplied.entity, &supplied.context, &supplied.relation, &supplied.outcome) != "corrected" {
        return "failed";
    }
    if let Some(held) = ground.held(sentence) {
        if held.proposed_mode != proposed.mode || held.proposed_polarity != proposed.polarity {
            return "failed";
        }
    }
    if ground.validate_reading(sentence, &supplied.mode, &supplied.polarity, &supplied.entity, &supplied.context, &supplied.relation, &supplied.outcome, "north") == "refused" {
        return "failed";
    }
    if ground.validate_reading(sentence, &supplied.mode, &supplied.polarity, &supplied.entity, &supplied.context, &supplied.relation, &supplied.outcome, "south") != "consistent" {
        return "failed";
    }
    index.observe(&Exposure {
        sentence: sentence.into(),
        mode: supplied.mode.clone(),
        polarity: supplied.polarity.clone(),
        entity: supplied.entity.clone(),
        context: supplied.context.clone(),
        relation: supplied.relation.clone(),
        outcome: supplied.outcome.clone(),
    });
    if matched { "confirmed" } else { "corrected" }
}

fn withdraw(ground: &mut Ground, index: &mut Index, sentence: &str) -> bool {
    if ground.revoke_reading(sentence, "north") != "revoked" {
        return false;
    }
    index.retract(sentence);
    ground.held(sentence).is_some_and(|held| held.standing != "consistent")
}

fn plant_band(ground: &mut Ground, index: &mut Index, patterns: usize) -> (usize, usize) {
    let mut confirmed = 0usize;
    let mut corrected = 0usize;
    let already = index.len();
    for pattern in already..patterns {
        for n in 0..10 {
            let (sentence, supplied) = line(pattern, n);
            let proposed = if n % 2 == 0 { supplied.clone() } else { flipped(&supplied) };
            match decide(ground, index, &sentence, &proposed, Some(&supplied)) {
                "confirmed" => confirmed += 1,
                "corrected" => corrected += 1,
                _ => {}
            }
        }
    }
    (confirmed, corrected)
}

fn flipped(fields: &Fields) -> Fields {
    let mut wrong = fields.clone();
    wrong.polarity = if fields.polarity == "negative" { "positive".into() } else { "negative".into() };
    wrong.entity = "e9".into();
    wrong
}

fn line(pattern: usize, n: usize) -> (String, Fields) {
    let a = WORDS[pattern % 10];
    let b = WORDS[(pattern / 10) % 10];
    let c = WORDS[(pattern / 100) % 10];
    let entity = if n >= 50 { "e7" } else { ["e0", "e1", "e2"][n % 3] };
    let outcome = if n >= 50 { "a7" } else { ["a0", "a1"][(n / 3) % 2] };
    let context = if n >= 50 { "c0" } else { ["c0", "c1"][(n / 6) % 2] };
    let negative = pattern % 2 == 1;
    let sentence = if negative {
        format!("{a} {b} {c} the {entity} is not {outcome} at {context}")
    } else {
        format!("{a} {b} {c} the {entity} is {outcome} at {context}")
    };
    let polarity = if negative { "negative" } else { "positive" };
    let relation = if negative { "is not" } else { "is" };
    (sentence, fields("assertion", polarity, entity, context, relation, outcome))
}

fn time_queries(ground: &Ground, index: &Index, sentence: &str, times: usize) -> u128 {
    let started = Instant::now();
    for _ in 0..times {
        let _ = index.apply(ground, sentence);
    }
    started.elapsed().as_nanos() / times as u128
}

fn prepared() -> Ground {
    let mut ground = Ground::new();
    for word in ["pine", "ember", "coal", "quartz", "v00000", "e0", "e1", "e2", "e7", "e9"] {
        ground.name(word, "entity");
    }
    for word in ["warm", "red", "black", "blue", "a0", "a1", "a7"] {
        ground.name(word, "attribute");
    }
    for word in ["c0", "c1"] {
        ground.name(word, "context");
    }
    ground.admit("lamp is hot at dawn", "north");
    ground.admit("lamp is hot at dawn", "south");
    ground.admit("v00000 is hot at dawn", "north");
    ground.admit("v00000 is hot at dawn", "south");
    ground.admit("v00000 is cold at dawn", "north");
    ground.admit("v00000 is cold at dawn", "south");
    ground
}

struct Turn {
    opened: bool,
    refused: bool,
    loaded: bool,
    forwards: u64,
    mode: String,
    polarity: String,
    entity: String,
    context: String,
    outcome: String,
    active: usize,
}

fn turn(gate: &mut MaslowGate, ordinary: &Path, readout: &Path, ground: &Ground, index: &Index, sentence: &str) -> Result<Turn> {
    let step = unify::serve_with(ground, index, sentence);
    if step.path != "neural" {
        return Ok(Turn {
            opened: false,
            refused: false,
            loaded: false,
            forwards: 0,
            mode: String::new(),
            polarity: String::new(),
            entity: String::new(),
            context: String::new(),
            outcome: String::new(),
            active: 0,
        });
    }
    match open_reader(gate, ordinary, readout, sentence)? {
        Opened::Refused { loaded } => Ok(Turn {
            opened: false,
            refused: true,
            loaded,
            forwards: 0,
            mode: String::new(),
            polarity: String::new(),
            entity: String::new(),
            context: String::new(),
            outcome: String::new(),
            active: gate.active_language_parameters(),
        }),
        Opened::Read { forward_count, mode, polarity, entity, context, outcome, active } => Ok(Turn {
            opened: true,
            refused: false,
            loaded: true,
            forwards: forward_count,
            mode,
            polarity,
            entity,
            context,
            outcome,
            active,
        }),
    }
}

enum Opened {
    Read { forward_count: u64, mode: String, polarity: String, entity: String, context: String, outcome: String, active: usize },
    Refused { loaded: bool },
}

fn open_reader(gate: &mut MaslowGate, ordinary: &Path, readout: &Path, sentence: &str) -> Result<Opened> {
    if gate.authorize_local_reader().is_err() {
        return Ok(Opened::Refused { loaded: false });
    }
    gate.begin_reader(readout, LEADING_PARAMETERS)?;
    let trace = match trace_split(ordinary, readout, sentence) {
        Ok(trace) => trace,
        Err(error) => {
            gate.release_language();
            return Err(error);
        }
    };
    if let Err(error) = gate.charge_reader_forward().and_then(|_| gate.charge_reader_forward()) {
        gate.release_language();
        return Err(error);
    }
    let last = trace.words.last();
    gate.release_language();
    Ok(Opened::Read {
        forward_count: trace.forwards,
        mode: last.map(|word| word.mode.clone()).unwrap_or_default(),
        polarity: last.map(|word| word.polarity.clone()).unwrap_or_default(),
        entity: last.map(|word| word.entity.clone()).unwrap_or_default(),
        context: last.map(|word| word.context.clone()).unwrap_or_default(),
        outcome: last.map(|word| word.outcome.clone()).unwrap_or_default(),
        active: gate.active_language_parameters(),
    })
}

fn hierarchical(dir: &Path) -> Result<Vec<(u64, PathBuf)>> {
    let mut found = Vec::new();
    for seed in [9101u64, 9102, 9103, 9104] {
        let path = dir.join(format!("maslow_v1030b_compose_hierarchical_{seed}.safetensors"));
        if path.is_file() {
            found.push((seed, path));
        }
    }
    if found.is_empty() {
        anyhow::bail!("the hierarchical grammatical reader is missing; run transfer first");
    }
    Ok(found)
}

fn snapshot(dir: &Path) -> Vec<(String, Vec<u8>)> {
    let mut files = Vec::new();
    let Ok(entries) = std::fs::read_dir(dir) else { return files };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        let kept = name.starts_with("maslow_v1030b_compose_balanced_") || name.starts_with("maslow_v1030b_compose_hierarchical_") || name == "maslow_v1030b_ordinary.safetensors";
        if kept {
            if let Ok(bytes) = std::fs::read(entry.path()) {
                files.push((name, bytes));
            }
        }
    }
    files.sort();
    files
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::consolidate::DerivedApply;

    #[test]
    fn a_wrong_proposal_is_corrected_and_a_shape_bucket_is_not_the_catalog() {
        let mut ground = prepared();
        let mut index = Index::from_ground(&ground);
        let facts = ground.facts();
        let proposed = fields("question", "positive", "quartz", "", "query", "blue");
        let supplied = fields("question", "negative", "quartz", "", "query", "blue");
        assert_eq!(decide(&mut ground, &mut index, INJECTED, &proposed, Some(&supplied)), "corrected");
        let kept = ground.held(INJECTED).unwrap();
        assert_eq!(kept.proposed_polarity, "positive");
        assert_eq!(kept.polarity, "negative");
        assert_eq!(kept.standing, "consistent");
        assert_eq!(decide(&mut ground, &mut index, WITHHOLD, &proposed, None), "withheld");
        assert_eq!(ground.held(WITHHOLD).unwrap().standing, "unverified");
        assert_eq!(index.bucket(&ground, WITHHOLD), 0);
        for (sentence, entity, outcome) in NEURAL {
            let wrong = fields("assertion", "positive", "sun", "day", "", "green");
            let right = fields("question", "negative", entity, "", "query", outcome);
            assert_eq!(decide(&mut ground, &mut index, sentence, &wrong, Some(&right)), "corrected");
            let kept = ground.held(sentence).unwrap();
            assert_eq!(kept.proposed_mode, "assertion");
            assert_eq!(kept.entity, entity);
            assert_ne!(kept.entity, "sun");
        }
        assert!(matches!(index.apply(&ground, "is the bell not blue"), DerivedApply::One(_)));
        assert_eq!(index.bucket(&ground, "is the bell not blue"), 1);
        assert!(withdraw(&mut ground, &mut index, NEURAL[0].0));
        assert!(matches!(index.apply(&ground, "is the bell not blue"), DerivedApply::None));
        let (confirmed, corrected) = plant_band(&mut ground, &mut index, 10);
        assert_eq!(confirmed, 50);
        assert_eq!(corrected, 50);
        assert_eq!(index.len(), 10);
        let query = line(0, 99);
        assert_eq!(index.bucket(&ground, &query.0), 1);
        let bound = unify::serve_with(&ground, &index, &query.0);
        assert_eq!(bound.path, "frame");
        assert_eq!(bound.entity, "e7");
        assert_eq!(bound.outcome, "a7");
        let odd = line(0, 1);
        let odd_held = ground.held(&odd.0).unwrap();
        assert_ne!(odd_held.proposed_polarity, odd_held.polarity);
        assert_eq!(odd_held.entity, "e1");
        assert_eq!(ground.facts(), facts);
        let mut gate = MaslowGate::new(1_000);
        let refused = turn(&mut gate, Path::new("missing-backbone"), Path::new("missing-readout"), &ground, &index, "the lamp hot is").unwrap();
        assert!(refused.refused);
        assert!(!refused.loaded);
        assert_eq!(gate.active_language_parameters(), 0);
    }
}
