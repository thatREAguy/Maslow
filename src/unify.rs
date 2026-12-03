//! v0.10.31 unified runtime.
//! The parser and the derived frames are one path. The ledger answers.
//! A frame is not a fact. choose() is not this path. No parameter is added.

use crate::consolidate::{DerivedApply, Index};
use crate::foundation::LEADING_PARAMETERS;
use crate::ground::{Ground, PathChoice};
use crate::revise::{self, Probe};
use anyhow::Result;
use std::path::Path;

const FILE: &str = "maslow_revise_lexicon.txt";

pub struct Step {
    pub path: &'static str,
    pub decision: &'static str,
    pub surface: String,
    pub mode: String,
    pub polarity: String,
    pub entity: String,
    pub context: String,
    pub relation: String,
    pub outcome: String,
}

pub fn run(dir: &Path) -> Result<()> {
    let before = snapshot(dir);
    let path = dir.join(FILE);
    if !path.is_file() {
        anyhow::bail!("the corrected exposures are missing; run revise first");
    }
    let ground = Ground::load(&path)?;
    let facts = ground.facts();
    let report = judge(&ground);
    let guards = guards();
    if ground.facts() != facts || before != snapshot(dir) {
        anyhow::bail!("unify changed the lexicon or a preserved candidate");
    }
    println!("=== UNIFY v0.10.31 ===");
    println!("Leading reader v0.9.4.7 parameters {LEADING_PARAMETERS}. Neural parameters added: 0. choose() is not this path.");
    print_report(&report);
    print_guards(&guards);
    if !report.held || !guards.held {
        anyhow::bail!("the unified runtime did not hold");
    }
    println!("neural opens 0. promoted: false.");
    println!("PASS: the unified runtime held. A frame is not a fact.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let path = dir.join(FILE);
    if !path.is_file() {
        anyhow::bail!("the corrected exposures are missing; run revise first");
    }
    let ground = Ground::load(&path)?;
    let report = judge(&ground);
    println!("=== UNIFY RELOAD v0.10.31 ===");
    println!("Checkpoint loaded: false. Neural opens 0.");
    print_report(&report);
    if !report.held {
        anyhow::bail!("the unified answers did not survive");
    }
    println!("PASS: the unified runtime reloaded without the reader.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

struct Report {
    transfer_bound: usize,
    transfer_frame: usize,
    transfer_parser: usize,
    transfer_wrong: usize,
    transfer_missing: usize,
    lamp_bound: bool,
    lamp_missing: bool,
    parser_still_neural: bool,
    known_answer: bool,
    frame_answer: bool,
    other_attribute_missing: bool,
    contradicted: bool,
    unknown_neural: bool,
    held: bool,
}

struct Guards {
    scale_recalled: bool,
    scale_frame: bool,
    scale_missing: bool,
    revoked: bool,
    disputed: bool,
    held: bool,
}

fn judge(ground: &Ground) -> Report {
    let index = Index::from_ground(ground);
    let (_, transfer) = revise::split_probes();
    let mut transfer_bound = 0usize;
    let mut transfer_frame = 0usize;
    let mut transfer_parser = 0usize;
    let mut transfer_wrong = 0usize;
    let mut transfer_missing = 0usize;
    for probe in &transfer {
        let step = serve_with(ground, &index, &probe.sentence);
        if (step.path == "frame" || step.path == "parser") && same(&step, probe) {
            transfer_bound += 1;
            if step.path == "frame" {
                transfer_frame += 1;
            } else {
                transfer_parser += 1;
            }
            if step.decision == "missing" {
                transfer_missing += 1;
            }
        } else {
            transfer_wrong += 1;
        }
    }
    let lamp = serve_with(ground, &index, "is the lamp not red");
    let lamp_bound = lamp.path == "frame" && lamp.mode == "question" && lamp.polarity == "negative" && lamp.entity == "lamp" && lamp.outcome == "red" && lamp.context.is_empty();
    let lamp_missing = lamp.decision == "missing";
    let parser_still_neural = ground.choose("is the lamp not red") == PathChoice::Neural;
    let known = serve_with(ground, &index, "what is v00002 at dawn");
    let known_answer = known.path == "parser" && known.decision == "reconstructed" && known.surface == "v00002 is hot at dawn";
    let framed = serve_with(ground, &index, "is v00002 hot at dawn");
    let frame_answer = framed.path == "frame" && framed.decision == "reconstructed" && framed.surface == "v00002 is hot at dawn";
    let other = serve_with(ground, &index, "is v00002 cold at dawn");
    let other_attribute_missing = other.decision == "missing";
    let denied = serve_with(ground, &index, "what is v00000 at dawn");
    let contradicted = denied.decision == "refused" && denied.surface == "contradicted";
    let unknown = serve_with(ground, &index, "the lamp red is");
    let unknown_neural = unknown.path == "neural";
    let held = transfer_bound == transfer.len()
        && transfer_wrong == 0
        && transfer_missing == transfer.len()
        && lamp_bound
        && lamp_missing
        && parser_still_neural
        && known_answer
        && frame_answer
        && other_attribute_missing
        && contradicted
        && unknown_neural;
    Report {
        transfer_bound,
        transfer_frame,
        transfer_parser,
        transfer_wrong,
        transfer_missing,
        lamp_bound,
        lamp_missing,
        parser_still_neural,
        known_answer,
        frame_answer,
        other_attribute_missing,
        contradicted,
        unknown_neural,
        held,
    }
}

fn print_report(report: &Report) {
    println!(
        "transfer bound {}/40 frame {} parser {} wrong {} ledger missing {}.",
        report.transfer_bound, report.transfer_frame, report.transfer_parser, report.transfer_wrong, report.transfer_missing
    );
    println!("is the lamp not red -> frame {} ledger missing {}.", report.lamp_bound, report.lamp_missing);
    println!("choose() still neural: {}.", report.parser_still_neural);
    println!("what is v00002 at dawn -> reconstructed {}", report.known_answer);
    println!("is v00002 hot at dawn -> frame answer {}", report.frame_answer);
    println!("is v00002 cold at dawn -> missing {}", report.other_attribute_missing);
    println!("what is v00000 at dawn -> refused {}", report.contradicted);
    println!("unknown order neural: {}.", report.unknown_neural);
}

fn print_guards(guards: &Guards) {
    println!(
        "scale 10000 recalled {} frame {} missing {}.",
        guards.scale_recalled, guards.scale_frame, guards.scale_missing
    );
    println!("revoked frame kept: {}. disputed stored: {}.", !guards.revoked, !guards.disputed);
}

fn guards() -> Guards {
    let mut ground = prepared();
    retain_paid(&mut ground);
    for index in 0..10_000 {
        let entity = format!("k{index:05}");
        ground.name(&entity, "entity");
        let sentence = format!("{entity} is open at dawn");
        ground.admit(&sentence, "north");
        ground.admit(&sentence, "south");
    }
    let index = Index::from_ground(&ground);
    let recalled = serve_with(&ground, &index, "what is k05000 at dawn");
    let framed = serve_with(&ground, &index, "is k05000 open at dawn");
    let missing = serve_with(&ground, &index, "what is k05000 at frost");
    let scale_recalled = recalled.path == "parser" && recalled.decision == "reconstructed" && recalled.surface == "k05000 is open at dawn";
    let scale_frame = framed.path == "frame" && framed.decision == "reconstructed" && framed.surface == "k05000 is open at dawn";
    let scale_missing = missing.decision == "missing" && serve_with(&ground, &index, "is k05000 shut at dawn").decision == "missing";
    let revoked = revoked_frame_drops();
    let disputed = disputed_frame_stores_nothing();
    Guards {
        held: scale_recalled && scale_frame && scale_missing && revoked && disputed,
        scale_recalled,
        scale_frame,
        scale_missing,
        revoked,
        disputed,
    }
}

fn revoked_frame_drops() -> bool {
    let mut ground = prepared();
    let samples = [("is the sky not blue", "sky", "blue"), ("is the coal not black", "coal", "black"), ("is the snow not white", "snow", "white")];
    for (sentence, entity, outcome) in samples {
        ground.propose_reading(sentence, "question", "negative", entity, "", "query", outcome);
        ground.validate_reading(sentence, "question", "negative", entity, "", "query", outcome, "north");
        ground.validate_reading(sentence, "question", "negative", entity, "", "query", outcome, "south");
    }
    if serve(&ground, "is the lamp not red").path != "frame" {
        return false;
    }
    if ground.revoke_reading(samples[0].0, "stranger") != "refused" {
        return false;
    }
    if ground.revoke_reading(samples[0].0, "north") != "revoked" {
        return false;
    }
    serve(&ground, "is the lamp not red").path != "frame" && ground.facts() == 0
}

fn disputed_frame_stores_nothing() -> bool {
    let mut ground = prepared();
    let questions = [("is the sky blue", "sky", "blue"), ("is the coal black", "coal", "black"), ("is the snow white", "snow", "white")];
    let assertions = [("is the pine blue", "pine", "blue"), ("is the bell gray", "bell", "gray"), ("is the river white", "river", "white")];
    for (sentence, entity, outcome) in questions {
        ground.propose_reading(sentence, "question", "positive", entity, "", "query", outcome);
        ground.validate_reading(sentence, "question", "positive", entity, "", "query", outcome, "north");
        ground.validate_reading(sentence, "question", "positive", entity, "", "query", outcome, "south");
    }
    for (sentence, entity, outcome) in assertions {
        ground.propose_reading(sentence, "assertion", "positive", entity, "", "is", outcome);
        ground.validate_reading(sentence, "assertion", "positive", entity, "", "is", outcome, "north");
        ground.validate_reading(sentence, "assertion", "positive", entity, "", "is", outcome, "south");
    }
    let step = serve(&ground, "is the lamp green");
    step.path == "refuse" && step.decision == "disputed" && ground.facts() == 0
}

pub fn serve(ground: &Ground, sentence: &str) -> Step {
    let index = Index::from_ground(ground);
    serve_with(ground, &index, sentence)
}

pub(crate) fn serve_with(ground: &Ground, index: &Index, sentence: &str) -> Step {
    let read = ground.lexical(sentence);
    if read.ambiguous {
        return bare("refuse", "ambiguous");
    }
    if sentence.split_whitespace().any(|word| !function_or_known(ground, word)) {
        return bare("clarify", "clarify");
    }
    if let Some(held) = ground.held(sentence) {
        if held.standing == "consistent" {
            let (decision, surface) = ledger(ground, &held.entity, &held.context, &held.polarity, &held.outcome);
            return full("reading", decision, surface, &held.mode, &held.polarity, &held.entity, &held.context, &held.relation, &held.outcome);
        }
    }
    if let Some((entity, context, relation, outcome)) = ground.known_fields(sentence) {
        let polarity = if relation == "is not" { "negative" } else { "positive" };
        let mode = "assertion";
        let (decision, surface) = ledger(ground, &entity, &context, polarity, &outcome);
        return full("parser", decision, surface, mode, polarity, &entity, &context, &relation, &outcome);
    }
    let asked = ground.ask(sentence);
    if matches!(asked.0, "reconstructed" | "qualified" | "missing" | "refused" | "withheld") {
        return full("parser", asked.0, asked.1, "question", "", "", "", "query", "");
    }
    match index.apply(ground, sentence) {
        DerivedApply::One(bound) => {
            let (decision, surface) = ledger(ground, &bound.entity, &bound.context, &bound.polarity, &bound.outcome);
            full("frame", decision, surface, &bound.mode, &bound.polarity, &bound.entity, &bound.context, &bound.relation, &bound.outcome)
        }
        DerivedApply::Many => bare("refuse", "disputed"),
        DerivedApply::None if read.complete && !read.entity.is_empty() && !read.outcome.is_empty() => bare("neural", "neural"),
        DerivedApply::None => bare("refuse", "refuse"),
    }
}

fn ledger(ground: &Ground, entity: &str, context: &str, polarity: &str, outcome: &str) -> (&'static str, String) {
    if entity.is_empty() || outcome.is_empty() {
        return ("missing", String::new());
    }
    let (relation, opposite) = if polarity == "negative" { ("is not", "is") } else { ("is", "is not") };
    let own = ground.standing(entity, context, relation, outcome);
    let other = ground.standing(entity, context, opposite, outcome);
    let asked = said(entity, context, polarity == "negative", outcome);
    let opposite_said = said(entity, context, polarity != "negative", outcome);
    match (own, other) {
        (Some("contradicted"), _) | (_, Some("contradicted")) => ("refused", "contradicted".into()),
        (Some("consistent"), Some("consistent")) => ("refused", "contradicted".into()),
        (Some("consistent"), _) => ("reconstructed", asked),
        (_, Some("consistent")) if polarity == "negative" => ("affirmative", opposite_said),
        (_, Some("consistent")) => ("negative", opposite_said),
        (Some("unverified"), _) | (_, Some("unverified")) => ("withheld", String::new()),
        _ => ("missing", String::new()),
    }
}

fn said(entity: &str, context: &str, negative: bool, outcome: &str) -> String {
    let core = if negative { format!("{entity} is not {outcome}") } else { format!("{entity} is {outcome}") };
    if context.is_empty() { core } else { format!("{core} at {context}") }
}

fn function_or_known(ground: &Ground, word: &str) -> bool {
    matches!(word, "a" | "the" | "is" | "not" | "at" | "by" | "during" | "when" | "if" | "of" | "in" | "on" | "and" | "what" | "with" | "how") || !ground.word_kind(word).is_empty()
}

fn same(step: &Step, probe: &Probe) -> bool {
    step.mode == probe.mode && step.polarity == probe.polarity && step.entity == probe.entity && step.context == probe.context && step.relation == probe.relation && step.outcome == probe.outcome
}

fn bare(path: &'static str, decision: &'static str) -> Step {
    full(path, decision, String::new(), "", "", "", "", "", "")
}

fn full(path: &'static str, decision: &'static str, surface: String, mode: &str, polarity: &str, entity: &str, context: &str, relation: &str, outcome: &str) -> Step {
    Step {
        path,
        decision,
        surface,
        mode: mode.into(),
        polarity: polarity.into(),
        entity: entity.into(),
        context: context.into(),
        relation: relation.into(),
        outcome: outcome.into(),
    }
}

fn prepared() -> Ground {
    let mut ground = Ground::new();
    for word in ["sun", "sky", "coal", "snow", "pine"] {
        ground.name(word, "entity");
    }
    for word in ["red", "blue", "gray", "green", "white", "black"] {
        ground.name(word, "attribute");
    }
    ground.name("night", "context");
    ground
}

fn retain_paid(ground: &mut Ground) {
    let (paid, _) = revise::split_probes();
    for probe in &paid {
        ground.propose_reading(&probe.sentence, probe.mode, probe.polarity, &probe.entity, &probe.context, probe.relation, &probe.outcome);
        ground.validate_reading(&probe.sentence, probe.mode, probe.polarity, &probe.entity, &probe.context, probe.relation, &probe.outcome, "north");
        ground.validate_reading(&probe.sentence, probe.mode, probe.polarity, &probe.entity, &probe.context, probe.relation, &probe.outcome, "south");
    }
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

    #[test]
    fn a_witness_of_the_old_fields_does_not_confirm_the_correction() {
        let mut ground = Ground::new();
        let sentence = "is the sky not blue";
        ground.propose_reading(sentence, "assertion", "positive", "sun", "", "is", "green");
        assert_eq!(ground.validate_reading(sentence, "assertion", "positive", "sun", "", "is", "green", "north"), "unverified");
        assert_eq!(ground.correct_reading(sentence, "question", "negative", "sky", "", "query", "blue"), "corrected");
        assert_eq!(ground.validate_reading(sentence, "question", "negative", "sky", "", "query", "blue", "south"), "unverified");
        assert_eq!(ground.reading(sentence).unwrap().0, "unverified");
        assert_eq!(ground.validate_reading(sentence, "question", "negative", "sky", "", "query", "blue", "north"), "consistent");
        assert_eq!(ground.revoke_reading(sentence, "north"), "revoked");
        assert_eq!(ground.reading(sentence).unwrap().0, "unverified");
        assert_eq!(ground.facts(), 0);
    }

    #[test]
    fn the_unified_path_binds_the_transfer_set_and_answers_from_the_ledger() {
        let mut ground = prepared();
        retain_paid(&mut ground);
        ground.name("v00002", "entity");
        ground.name("v00000", "entity");
        ground.admit("v00002 is hot at dawn", "north");
        ground.admit("v00002 is hot at dawn", "south");
        ground.admit("v00000 is hot at dawn", "north");
        ground.admit("v00000 is hot at dawn", "south");
        ground.admit("v00000 is cold at dawn", "north");
        ground.admit("v00000 is cold at dawn", "south");
        ground.admit("lamp is red at dawn", "north");
        ground.admit("lamp is red at dawn", "south");
        let facts = ground.facts();
        let report = judge(&ground);
        assert!(report.held, "bound {} frame {} parser {} wrong {} missing {}", report.transfer_bound, report.transfer_frame, report.transfer_parser, report.transfer_wrong, report.transfer_missing);
        let asked = serve(&ground, "is lamp red at dawn");
        assert_eq!(asked.path, "frame");
        assert_eq!(asked.decision, "reconstructed");
        assert_eq!(asked.surface, "lamp is red at dawn");
        let denied = serve(&ground, "is lamp not red at dawn");
        assert_eq!(denied.path, "frame");
        assert_eq!(denied.decision, "affirmative");
        assert_eq!(denied.surface, "lamp is red at dawn");
        ground.admit("lamp is not shut at dawn", "north");
        ground.admit("lamp is not shut at dawn", "south");
        let negative = serve(&ground, "lamp is not shut at dawn");
        assert_eq!(negative.decision, "reconstructed");
        assert_eq!(negative.surface, "lamp is not shut at dawn");
        let opposite = serve(&ground, "lamp is shut at dawn");
        assert_eq!(opposite.decision, "negative");
        assert_eq!(opposite.surface, "lamp is not shut at dawn");
        assert_eq!(ground.facts(), facts + 1);
        let guards = guards();
        assert!(guards.held, "scale {} {} {} revoked {} disputed {}", guards.scale_recalled, guards.scale_frame, guards.scale_missing, guards.revoked, guards.disputed);
        ground.save(&std::env::temp_dir().join(format!("maslow_unify_{}.txt", std::process::id()))).unwrap();
        let loaded = Ground::load(&std::env::temp_dir().join(format!("maslow_unify_{}.txt", std::process::id()))).unwrap();
        let again = serve(&loaded, "what is v00002 at dawn");
        assert_eq!(again.decision, "reconstructed");
        assert_eq!(again.surface, "v00002 is hot at dawn");
        assert_eq!(loaded.choose("is the lamp not red"), PathChoice::Neural);
    }
}
