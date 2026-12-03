//! v0.10.31 compositional consolidation.
//! A repeated correction can become a frame. The frame is derived from those corrections.
//! It is not written into the parser. A new sentence can fill the frame without the reader.
//! Filling a frame does not store a fact.

use crate::foundation::LEADING_PARAMETERS;
use crate::ground::Ground;
use crate::revise::{self, Probe};
use anyhow::Result;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

const FILE: &str = "maslow_revise_lexicon.txt";
const SUPPORT: usize = 3;

#[derive(Clone, Debug, PartialEq, Eq)]
enum Part {
    Fixed(String),
    Entity,
    Outcome,
    Context,
}

struct Pattern {
    key: String,
    parts: Vec<Part>,
    mode: String,
    polarity: String,
    relation: String,
    support: usize,
}

struct Frame {
    mode: String,
    polarity: String,
    entity: String,
    context: String,
    relation: String,
    outcome: String,
}

enum Apply {
    One(Frame),
    None,
    Many,
}

pub fn run(dir: &Path) -> Result<()> {
    let before = snapshot(dir);
    let path = dir.join(FILE);
    if !path.is_file() {
        anyhow::bail!("the corrected exposures are missing; run revise first");
    }
    let bytes = std::fs::metadata(&path).map(|meta| meta.len()).unwrap_or(0);
    let ground = Ground::load(&path)?;
    let report = score(&ground);
    println!("=== CONSOLIDATE v0.10.31 ===");
    println!("Leading reader v0.9.4.7 parameters {LEADING_PARAMETERS}. Neural parameters added: 0. The reader is not opened.");
    println!("Patterns are derived from the corrected exposures. They are not written into the parser.");
    print_report(&report, bytes);
    if !report.held {
        anyhow::bail!("the consolidation read did not hold");
    }
    let after = snapshot(dir);
    if before != after {
        anyhow::bail!("consolidate changed a preserved candidate");
    }
    println!("neural opens 0. promoted: false.");
    println!("PASS: the consolidation protocol held. A pattern is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let path = dir.join(FILE);
    if !path.is_file() {
        anyhow::bail!("the corrected exposures are missing; run revise first");
    }
    let ground = Ground::load(&path)?;
    let report = score(&ground);
    println!("=== CONSOLIDATE RELOAD v0.10.31 ===");
    println!("Checkpoint loaded: false. Neural opens 0. Patterns stored on disk: false.");
    if !report.held {
        anyhow::bail!("the derived frames did not survive");
    }
    println!(
        "is the lamp not red -> {} {} {} {}.",
        report.lamp_mode, report.lamp_polarity, report.lamp_entity, report.lamp_outcome
    );
    println!(
        "transfer structural {}/40 wrong {}. adversarial wrong {}.",
        report.transfer_structural, report.transfer_wrong, report.adversarial_wrong
    );
    println!("what is v00000 at dawn -> refused contradicted");
    println!("PASS: the derived frames reloaded without the reader.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

struct Report {
    exposures: usize,
    patterns: usize,
    parser_untouched: bool,
    lamp_mode: String,
    lamp_polarity: String,
    lamp_entity: String,
    lamp_outcome: String,
    lamp_structural: bool,
    transfer_structural: usize,
    transfer_wrong: usize,
    transfer_unbound: usize,
    transfer_ambiguous: usize,
    adversarial_wrong: usize,
    adversarial_unbound: usize,
    facts_unchanged: bool,
    assertion_stored: bool,
    ledger_missing: bool,
    contradicted: bool,
    held: bool,
    shown: Vec<String>,
}

fn score(ground: &Ground) -> Report {
    let exposures = ground.consistent_exposures();
    let patterns = induce(&exposures);
    let facts = ground.facts();
    let lamp = apply(ground, &patterns, "is the lamp not red");
    let (lamp_mode, lamp_polarity, lamp_entity, lamp_outcome, lamp_structural) = match &lamp {
        Apply::One(frame) if frame.mode == "question" && frame.polarity == "negative" && frame.entity == "lamp" && frame.context.is_empty() && frame.relation == "query" && frame.outcome == "red" => {
            (frame.mode.clone(), frame.polarity.clone(), frame.entity.clone(), frame.outcome.clone(), true)
        }
        Apply::One(frame) => (frame.mode.clone(), frame.polarity.clone(), frame.entity.clone(), frame.outcome.clone(), false),
        _ => (String::new(), String::new(), String::new(), String::new(), false),
    };
    let parser_untouched = ground.choose("is the lamp not red") == crate::ground::PathChoice::Neural && ground.known_fields("is the lamp not red").is_none();
    let (_, transfer) = revise::split_probes();
    let mut transfer_structural = 0usize;
    let mut transfer_wrong = 0usize;
    let mut transfer_unbound = 0usize;
    let mut transfer_ambiguous = 0usize;
    for probe in &transfer {
        match apply(ground, &patterns, &probe.sentence) {
            Apply::One(frame) if same(&frame, probe) && ground.standing(&frame.entity, &frame.context, &frame.relation, &frame.outcome).is_none() => transfer_structural += 1,
            Apply::One(_) => transfer_wrong += 1,
            Apply::Many => transfer_ambiguous += 1,
            Apply::None => transfer_unbound += 1,
        }
    }
    let mut adversarial_wrong = 0usize;
    let mut adversarial_unbound = 0usize;
    for (sentence, expected) in adversarial() {
        match (apply(ground, &patterns, sentence), expected) {
            (Apply::None, None) => adversarial_unbound += 1,
            (Apply::One(frame), Some(expect)) if frame.mode == expect.0 && frame.polarity == expect.1 && frame.entity == expect.2 && frame.context == expect.3 && frame.relation == expect.4 && frame.outcome == expect.5 => {}
            _ => adversarial_wrong += 1,
        }
    }
    let assertion = transfer.iter().find(|probe| probe.mode == "assertion" && probe.polarity == "positive");
    let assertion_stored = assertion.is_some_and(|probe| ground.standing(&probe.entity, &probe.context, probe.relation, &probe.outcome).is_some());
    let ledger_missing = assertion.is_some_and(|probe| ground.ask(&format!("what is {} at {}", probe.entity, probe.context)).0 == "missing");
    let contradicted = ground.ask("what is v00000 at dawn") == ("refused", "contradicted".into());
    let facts_unchanged = ground.facts() == facts;
    let held = exposures.len() == 100
        && patterns.len() >= 4
        && parser_untouched
        && lamp_structural
        && transfer_structural == transfer.len()
        && transfer_wrong == 0
        && transfer_ambiguous == 0
        && adversarial_wrong == 0
        && facts_unchanged
        && !assertion_stored
        && ledger_missing
        && contradicted
        && !patterns.iter().any(|pattern| pattern.support < SUPPORT);
    Report {
        exposures: exposures.len(),
        patterns: patterns.len(),
        parser_untouched,
        lamp_mode,
        lamp_polarity,
        lamp_entity,
        lamp_outcome,
        lamp_structural,
        transfer_structural,
        transfer_wrong,
        transfer_unbound,
        transfer_ambiguous,
        adversarial_wrong,
        adversarial_unbound,
        facts_unchanged,
        assertion_stored,
        ledger_missing,
        contradicted,
        held,
        shown: patterns.iter().map(show).collect(),
    }
}

fn print_report(report: &Report, bytes: u64) {
    println!(
        "exposures {}. patterns {}. disk rules 0. lexicon bytes {bytes}.",
        report.exposures, report.patterns
    );
    for pattern in &report.shown {
        println!("  {pattern}");
    }
    println!("parser still neural for an unseen frame: {}.", report.parser_untouched);
    println!(
        "is the lamp not red -> {} {} {} {}. structural {}.",
        report.lamp_mode, report.lamp_polarity, report.lamp_entity, report.lamp_outcome, report.lamp_structural
    );
    println!(
        "transfer structural {}/40 wrong {} unbound {} ambiguous {}.",
        report.transfer_structural, report.transfer_wrong, report.transfer_unbound, report.transfer_ambiguous
    );
    println!(
        "adversarial wrong {} unbound {}.",
        report.adversarial_wrong, report.adversarial_unbound
    );
    println!(
        "ledger facts unchanged: {}. reconstructed assertion stored: {}. ledger missing: {}.",
        report.facts_unchanged, report.assertion_stored, report.ledger_missing
    );
    println!("what is v00000 at dawn -> {}", if report.contradicted { "refused contradicted" } else { "not refused" });
}

fn same(frame: &Frame, probe: &Probe) -> bool {
    frame.mode == probe.mode && frame.polarity == probe.polarity && frame.entity == probe.entity && frame.context == probe.context && frame.relation == probe.relation && frame.outcome == probe.outcome
}

fn adversarial() -> Vec<(&'static str, Option<(&'static str, &'static str, &'static str, &'static str, &'static str, &'static str)>)> {
    vec![
        ("is not the lamp red", None),
        ("is the lamp red not", None),
        ("the lamp is not red", None),
        ("red is not the lamp", None),
        ("is the lamp not bell", None),
        ("is the red not blue", None),
        ("is the lamp not red blue", None),
        ("is the the lamp not red", None),
        ("is the lamp at dawn not red", None),
        ("is lamp not red by frost", None),
        ("is lamp not at frost red", None),
        ("is the lamp red", Some(("question", "positive", "lamp", "", "query", "red"))),
        ("at frost the lamp is not red", Some(("assertion", "negative", "lamp", "frost", "is not", "red"))),
    ]
}

fn induce(exposures: &[crate::ground::Exposure]) -> Vec<Pattern> {
    let mut groups: BTreeMap<String, Vec<&crate::ground::Exposure>> = BTreeMap::new();
    for exposure in exposures {
        let Some(key) = signature(exposure) else { continue };
        groups.entry(key).or_default().push(exposure);
    }
    let mut patterns = Vec::new();
    for group in groups.values() {
        if group.len() < SUPPORT {
            continue;
        }
        let Some(parts) = signature_parts(group[0]) else { continue };
        if !roles_vary(group, &parts) {
            continue;
        }
        patterns.push(Pattern {
            key: signature(group[0]).unwrap_or_default(),
            parts,
            mode: group[0].mode.clone(),
            polarity: group[0].polarity.clone(),
            relation: group[0].relation.clone(),
            support: group.len(),
        });
    }
    patterns
}

fn roles_vary(group: &[&crate::ground::Exposure], parts: &[Part]) -> bool {
    let mut entities = BTreeSet::new();
    let mut outcomes = BTreeSet::new();
    let mut contexts = BTreeSet::new();
    for exposure in group {
        entities.insert(exposure.entity.as_str());
        outcomes.insert(exposure.outcome.as_str());
        contexts.insert(exposure.context.as_str());
    }
    let entity = parts.iter().filter(|part| matches!(part, Part::Entity)).count() == 1 && entities.len() >= 2;
    let outcome = parts.iter().filter(|part| matches!(part, Part::Outcome)).count() == 1 && outcomes.len() >= 2;
    let context_slots = parts.iter().filter(|part| matches!(part, Part::Context)).count();
    let context = context_slots == 0 || (context_slots == 1 && contexts.len() >= 2);
    entity && outcome && context
}

fn signature(exposure: &crate::ground::Exposure) -> Option<String> {
    signature_parts(exposure).map(|parts| format!("{}|{}|{}|{}", exposure.mode, exposure.polarity, exposure.relation, parts.iter().map(part_key).collect::<Vec<_>>().join(" ")))
}

fn signature_parts(exposure: &crate::ground::Exposure) -> Option<Vec<Part>> {
    let tokens: Vec<&str> = exposure.sentence.split_whitespace().collect();
    if exposure.entity.is_empty() || exposure.outcome.is_empty() || exposure.mode.is_empty() || exposure.polarity.is_empty() || exposure.relation.is_empty() {
        return None;
    }
    if exposure.entity == exposure.outcome || exposure.entity == exposure.context || (!exposure.context.is_empty() && exposure.outcome == exposure.context) {
        return None;
    }
    let entity_at = unique_index(&tokens, &exposure.entity)?;
    let outcome_at = unique_index(&tokens, &exposure.outcome)?;
    let context_at = if exposure.context.is_empty() { None } else { Some(unique_index(&tokens, &exposure.context)?) };
    if Some(entity_at) == context_at || Some(outcome_at) == context_at {
        return None;
    }
    let mut parts = Vec::new();
    for (index, token) in tokens.iter().enumerate() {
        if index == entity_at {
            parts.push(Part::Entity);
        } else if index == outcome_at {
            parts.push(Part::Outcome);
        } else if Some(index) == context_at {
            parts.push(Part::Context);
        } else {
            parts.push(Part::Fixed((*token).to_string()));
        }
    }
    Some(parts)
}

fn apply(ground: &Ground, patterns: &[Pattern], sentence: &str) -> Apply {
    let tokens: Vec<&str> = sentence.split_whitespace().collect();
    let mut found = Vec::new();
    for pattern in patterns {
        if pattern.parts.len() != tokens.len() {
            continue;
        }
        let mut entity = String::new();
        let mut context = String::new();
        let mut outcome = String::new();
        let mut fits = true;
        for (part, token) in pattern.parts.iter().zip(tokens.iter()) {
            match part {
                Part::Fixed(word) if word == token => {}
                Part::Entity if ground.word_kind(token) == "entity" => entity = (*token).to_string(),
                Part::Outcome if ground.word_kind(token) == "attribute" => outcome = (*token).to_string(),
                Part::Context if ground.word_kind(token) == "context" => context = (*token).to_string(),
                _ => fits = false,
            }
        }
        if fits && !entity.is_empty() && !outcome.is_empty() {
            found.push(Frame {
                mode: pattern.mode.clone(),
                polarity: pattern.polarity.clone(),
                entity,
                context,
                relation: pattern.relation.clone(),
                outcome,
            });
        }
    }
    match found.len() {
        0 => Apply::None,
        1 => Apply::One(found.pop().unwrap()),
        _ => Apply::Many,
    }
}

fn part_key(part: &Part) -> String {
    match part {
        Part::Fixed(word) => format!("f:{word}"),
        Part::Entity => "entity".into(),
        Part::Outcome => "outcome".into(),
        Part::Context => "context".into(),
    }
}

fn unique_index(tokens: &[&str], word: &str) -> Option<usize> {
    let mut found = None;
    for (index, token) in tokens.iter().enumerate() {
        if *token == word {
            if found.is_some() {
                return None;
            }
            found = Some(index);
        }
    }
    found
}

pub(crate) struct Derived {
    pub mode: String,
    pub polarity: String,
    pub entity: String,
    pub context: String,
    pub relation: String,
    pub outcome: String,
}

pub(crate) enum DerivedApply {
    One(Derived),
    None,
    Many,
}

struct Group {
    parts: Vec<Part>,
    mode: String,
    polarity: String,
    relation: String,
    members: BTreeMap<String, (String, String, String)>,
    entities: BTreeMap<String, usize>,
    outcomes: BTreeMap<String, usize>,
    contexts: BTreeMap<String, usize>,
}

/// Patterns kept from the exposures that currently support them.
/// A changed exposure touches its own signature. The other signatures stay.
/// Distinct role counts are kept with the group. Admission does not rescan its members.
/// A query looks up the grammatical shape. It does not walk the catalog.
pub(crate) struct Index {
    groups: BTreeMap<String, Group>,
    placed: BTreeMap<String, String>,
    by_shape: BTreeMap<String, Vec<Pattern>>,
    key_shape: BTreeMap<String, String>,
}

impl Index {
    pub(crate) fn from_ground(ground: &Ground) -> Self {
        let mut index = Self {
            groups: BTreeMap::new(),
            placed: BTreeMap::new(),
            by_shape: BTreeMap::new(),
            key_shape: BTreeMap::new(),
        };
        index.sync(ground);
        index
    }

    pub(crate) fn sync(&mut self, ground: &Ground) {
        let exposures = ground.consistent_exposures();
        let mut live = BTreeSet::new();
        for exposure in &exposures {
            live.insert(exposure.sentence.clone());
            self.observe(exposure);
        }
        let stale: Vec<String> = self.placed.keys().filter(|sentence| !live.contains(sentence.as_str())).cloned().collect();
        for sentence in stale {
            self.retract(&sentence);
        }
    }

    pub(crate) fn observe(&mut self, exposure: &crate::ground::Exposure) {
        let Some(key) = signature(exposure) else {
            self.retract(&exposure.sentence);
            return;
        };
        let member = (exposure.entity.clone(), exposure.outcome.clone(), exposure.context.clone());
        let unchanged = self.placed.get(&exposure.sentence).is_some_and(|old| old == &key)
            && self.groups.get(&key).and_then(|group| group.members.get(&exposure.sentence)).is_some_and(|kept| kept == &member);
        if unchanged {
            return;
        }
        if self.placed.contains_key(&exposure.sentence) {
            self.retract(&exposure.sentence);
        }
        let Some(parts) = signature_parts(exposure) else { return };
        let group = self.groups.entry(key.clone()).or_insert_with(|| Group {
            parts,
            mode: exposure.mode.clone(),
            polarity: exposure.polarity.clone(),
            relation: exposure.relation.clone(),
            members: BTreeMap::new(),
            entities: BTreeMap::new(),
            outcomes: BTreeMap::new(),
            contexts: BTreeMap::new(),
        });
        add_count(&mut group.entities, &member.0);
        add_count(&mut group.outcomes, &member.1);
        add_count(&mut group.contexts, &member.2);
        group.members.insert(exposure.sentence.clone(), member);
        self.placed.insert(exposure.sentence.clone(), key.clone());
        self.refresh(&key);
    }

    pub(crate) fn retract(&mut self, sentence: &str) {
        let Some(key) = self.placed.remove(sentence) else { return };
        let empty = if let Some(group) = self.groups.get_mut(&key) {
            if let Some(member) = group.members.remove(sentence) {
                drop_count(&mut group.entities, &member.0);
                drop_count(&mut group.outcomes, &member.1);
                drop_count(&mut group.contexts, &member.2);
            }
            group.members.is_empty()
        } else {
            false
        };
        if empty {
            self.groups.remove(&key);
        }
        self.refresh(&key);
    }

    pub(crate) fn len(&self) -> usize {
        self.by_shape.values().map(|bucket| bucket.len()).sum()
    }

    pub(crate) fn rows(&self) -> Vec<(String, usize)> {
        let mut rows = Vec::new();
        for bucket in self.by_shape.values() {
            for pattern in bucket {
                rows.push((pattern.key.clone(), pattern.support));
            }
        }
        rows.sort();
        rows
    }

    /// The kept counts equal a recount of the members. This walks the members once, for a check, not on admission.
    pub(crate) fn counters_match(&self) -> bool {
        self.groups.values().all(|group| {
            let mut entities = BTreeMap::new();
            let mut outcomes = BTreeMap::new();
            let mut contexts = BTreeMap::new();
            for (entity, outcome, context) in group.members.values() {
                add_count(&mut entities, entity);
                add_count(&mut outcomes, outcome);
                add_count(&mut contexts, context);
            }
            entities == group.entities && outcomes == group.outcomes && contexts == group.contexts
        })
    }

    /// How many patterns share this sentence's grammatical shape. The catalog is not walked.
    pub(crate) fn bucket(&self, ground: &Ground, sentence: &str) -> usize {
        self.by_shape.get(&sentence_shape(ground, sentence)).map(|bucket| bucket.len()).unwrap_or(0)
    }

    pub(crate) fn apply(&self, ground: &Ground, sentence: &str) -> DerivedApply {
        match self.by_shape.get(&sentence_shape(ground, sentence)) {
            Some(bucket) => project(apply(ground, bucket, sentence)),
            None => DerivedApply::None,
        }
    }

    fn refresh(&mut self, key: &str) {
        self.remove_pattern(key);
        let Some(group) = self.groups.get(key) else { return };
        if group.members.len() < SUPPORT || !group_varies(group) {
            return;
        }
        let pattern = Pattern {
            key: key.to_string(),
            parts: group.parts.clone(),
            mode: group.mode.clone(),
            polarity: group.polarity.clone(),
            relation: group.relation.clone(),
            support: group.members.len(),
        };
        let shape = pattern_shape(&pattern.parts);
        self.key_shape.insert(key.to_string(), shape.clone());
        self.by_shape.entry(shape).or_default().push(pattern);
    }

    fn remove_pattern(&mut self, key: &str) {
        let Some(shape) = self.key_shape.remove(key) else { return };
        let empty = if let Some(bucket) = self.by_shape.get_mut(&shape) {
            bucket.retain(|pattern| pattern.key != key);
            bucket.is_empty()
        } else {
            false
        };
        if empty {
            self.by_shape.remove(&shape);
        }
    }
}

fn group_varies(group: &Group) -> bool {
    let entity = group.parts.iter().filter(|part| matches!(part, Part::Entity)).count() == 1 && group.entities.len() >= 2;
    let outcome = group.parts.iter().filter(|part| matches!(part, Part::Outcome)).count() == 1 && group.outcomes.len() >= 2;
    let context_slots = group.parts.iter().filter(|part| matches!(part, Part::Context)).count();
    let context = context_slots == 0 || (context_slots == 1 && group.contexts.len() >= 2);
    entity && outcome && context
}

fn add_count(counts: &mut BTreeMap<String, usize>, word: &str) {
    *counts.entry(word.to_string()).or_insert(0) += 1;
}

fn drop_count(counts: &mut BTreeMap<String, usize>, word: &str) {
    let Some(count) = counts.get_mut(word) else { return };
    *count -= 1;
    if *count == 0 {
        counts.remove(word);
    }
}

fn pattern_shape(parts: &[Part]) -> String {
    parts.iter().map(part_key).collect::<Vec<_>>().join(" ")
}

fn sentence_shape(ground: &Ground, sentence: &str) -> String {
    sentence
        .split_whitespace()
        .map(|token| match ground.word_kind(token) {
            "entity" => "entity".to_string(),
            "attribute" => "outcome".to_string(),
            "context" => "context".to_string(),
            _ => format!("f:{token}"),
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn project(applied: Apply) -> DerivedApply {
    match applied {
        Apply::One(frame) => DerivedApply::One(Derived {
            mode: frame.mode,
            polarity: frame.polarity,
            entity: frame.entity,
            context: frame.context,
            relation: frame.relation,
            outcome: frame.outcome,
        }),
        Apply::None => DerivedApply::None,
        Apply::Many => DerivedApply::Many,
    }
}

fn show(pattern: &Pattern) -> String {
    let surface = pattern
        .parts
        .iter()
        .map(|part| match part {
            Part::Fixed(word) => word.clone(),
            Part::Entity => "{entity}".into(),
            Part::Outcome => "{outcome}".into(),
            Part::Context => "{context}".into(),
        })
        .collect::<Vec<_>>()
        .join(" ");
    format!("{surface} -> {} {} {} support {}", pattern.mode, pattern.polarity, pattern.relation, pattern.support)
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
fn named(ground: &mut Ground) {
    for word in ["sun", "sky", "coal", "snow", "pine"] {
        ground.name(word, "entity");
    }
    for word in ["red", "blue", "gray", "green", "white", "black"] {
        ground.name(word, "attribute");
    }
    ground.name("night", "context");
}

#[cfg(test)]
fn retain(ground: &mut Ground, probe: &Probe) {
    ground.propose_reading(&probe.sentence, probe.mode, probe.polarity, &probe.entity, &probe.context, probe.relation, &probe.outcome);
    ground.validate_reading(&probe.sentence, probe.mode, probe.polarity, &probe.entity, &probe.context, probe.relation, &probe.outcome, "north");
    ground.validate_reading(&probe.sentence, probe.mode, probe.polarity, &probe.entity, &probe.context, probe.relation, &probe.outcome, "south");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ground::PathChoice;

    #[test]
    fn a_repeated_correction_is_a_frame_and_the_parser_does_not_learn_it() {
        let mut ground = Ground::new();
        named(&mut ground);
        let samples = [
            ("is the sky not blue", "sky", "blue"),
            ("is the coal not black", "coal", "black"),
            ("is the snow not white", "snow", "white"),
        ];
        for (sentence, entity, outcome) in samples {
            assert_eq!(ground.propose_reading(sentence, "assertion", "positive", "sun", "", "is", "green"), "unverified");
            assert_eq!(ground.correct_reading(sentence, "question", "negative", entity, "", "query", outcome), "corrected");
            assert_eq!(ground.validate_reading(sentence, "question", "negative", entity, "", "query", outcome, "north"), "unverified");
            assert_eq!(ground.validate_reading(sentence, "question", "negative", entity, "", "query", outcome, "south"), "consistent");
        }
        let patterns = induce(&ground.consistent_exposures());
        assert_eq!(patterns.len(), 1);
        assert!(patterns[0].support >= 3);
        match apply(&ground, &patterns, "is the lamp not red") {
            Apply::One(frame) => {
                assert_eq!(frame.mode, "question");
                assert_eq!(frame.polarity, "negative");
                assert_eq!(frame.entity, "lamp");
                assert_eq!(frame.outcome, "red");
                assert!(frame.context.is_empty());
                assert_eq!(frame.relation, "query");
            }
            other => panic!("the new sentence did not fill the frame: {}", matches!(other, Apply::None)),
        }
        assert_eq!(ground.choose("is the lamp not red"), PathChoice::Neural);
        assert!(ground.known_fields("is the lamp not red").is_none());
        assert!(matches!(apply(&ground, &patterns, "is the lamp not bell"), Apply::None));
        assert!(matches!(apply(&ground, &patterns, "is not the lamp red"), Apply::None));
        assert!(matches!(apply(&ground, &patterns, "the lamp is not red"), Apply::None));
        let facts = ground.facts();
        assert_eq!(facts, 0);
        let dir = std::env::temp_dir().join(format!("maslow_consolidate_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        ground.save(&dir.join("lexicon.txt")).unwrap();
        let text = std::fs::read_to_string(dir.join("lexicon.txt")).unwrap();
        assert!(text.lines().all(|line| !line.starts_with("pattern ")));
        let loaded = Ground::load(&dir.join("lexicon.txt")).unwrap();
        let again = induce(&loaded.consistent_exposures());
        assert!(matches!(apply(&loaded, &again, "is the lamp not red"), Apply::One(_)));
        assert_eq!(loaded.choose("is the lamp not red"), PathChoice::Neural);
        let mut two = Ground::new();
        named(&mut two);
        for (sentence, entity, outcome) in samples.into_iter().take(2) {
            two.propose_reading(sentence, "question", "negative", entity, "", "query", outcome);
            two.validate_reading(sentence, "question", "negative", entity, "", "query", outcome, "north");
            two.validate_reading(sentence, "question", "negative", entity, "", "query", outcome, "south");
        }
        assert!(induce(&two.consistent_exposures()).is_empty());
    }

    #[test]
    fn the_transfer_sentences_use_the_corrected_frames_and_store_no_fact() {
        let mut ground = Ground::new();
        named(&mut ground);
        ground.name("v00000", "entity");
        ground.name("v00002", "entity");
        ground.admit("v00002 is hot at dawn", "north");
        ground.admit("v00002 is hot at dawn", "south");
        ground.admit("v00000 is hot at dawn", "north");
        ground.admit("v00000 is hot at dawn", "south");
        ground.admit("v00000 is cold at dawn", "north");
        ground.admit("v00000 is cold at dawn", "south");
        let (paid, _) = revise::split_probes();
        for probe in &paid {
            retain(&mut ground, probe);
        }
        let report = score(&ground);
        assert!(report.parser_untouched, "the parser accepted a frame it was not given");
        assert_eq!(report.transfer_structural, 40, "structural {} wrong {} unbound {} ambiguous {}", report.transfer_structural, report.transfer_wrong, report.transfer_unbound, report.transfer_ambiguous);
        assert_eq!(report.transfer_wrong, 0);
        assert_eq!(report.adversarial_wrong, 0, "adversarial unbound {}", report.adversarial_unbound);
        assert!(report.facts_unchanged && !report.assertion_stored && report.ledger_missing && report.contradicted);
        assert!(report.held);
    }

    #[test]
    fn an_incremental_index_matches_the_full_derivation_until_one_exposure_is_revoked() {
        let mut ground = Ground::new();
        named(&mut ground);
        let samples = [
            ("is the sky not blue", "sky", "blue"),
            ("is the coal not black", "coal", "black"),
            ("is the snow not white", "snow", "white"),
            ("is the pine not green", "pine", "green"),
        ];
        let mut index = Index::from_ground(&ground);
        for (sentence, entity, outcome) in samples {
            ground.propose_reading(sentence, "question", "negative", entity, "", "query", outcome);
            ground.validate_reading(sentence, "question", "negative", entity, "", "query", outcome, "north");
            ground.validate_reading(sentence, "question", "negative", entity, "", "query", outcome, "south");
            let exposure = ground.consistent_exposures().into_iter().find(|item| item.sentence == sentence).unwrap();
            index.observe(&exposure);
        }
        let full = induce(&ground.consistent_exposures());
        assert_eq!(index.len(), full.len());
        assert!(index.len() >= 1);
        match index.apply(&ground, "is the lamp not red") {
            DerivedApply::One(frame) => {
                assert_eq!(frame.entity, "lamp");
                assert_eq!(frame.polarity, "negative");
            }
            other => panic!("the indexed frame was missing: {}", matches!(other, DerivedApply::None)),
        }
        assert_eq!(ground.revoke_reading(samples[0].0, "north"), "revoked");
        index.sync(&ground);
        let again = Index::from_ground(&ground);
        assert_eq!(index.len(), again.len());
        assert_eq!(index.len(), induce(&ground.consistent_exposures()).len());
        assert!(matches!(index.apply(&ground, "is the lamp not red"), DerivedApply::One(_)));
        assert_eq!(ground.revoke_reading(samples[1].0, "north"), "revoked");
        index.retract(samples[1].0);
        assert!(matches!(index.apply(&ground, "is the lamp not red"), DerivedApply::None));
        assert_eq!(index.len(), Index::from_ground(&ground).len());
    }

    #[test]
    fn a_repeated_entity_stays_counted_until_its_last_exposure_is_removed() {
        let mut ground = Ground::new();
        named(&mut ground);
        let samples = [
            ("is the sky not blue", "sky", "blue"),
            ("is the sky not gray", "sky", "gray"),
            ("is the coal not black", "coal", "black"),
            ("is the coal not white", "coal", "white"),
        ];
        let mut index = Index::from_ground(&ground);
        for (sentence, entity, outcome) in samples {
            ground.propose_reading(sentence, "question", "negative", entity, "", "query", outcome);
            ground.validate_reading(sentence, "question", "negative", entity, "", "query", outcome, "north");
            ground.validate_reading(sentence, "question", "negative", entity, "", "query", outcome, "south");
            let exposure = ground.consistent_exposures().into_iter().find(|item| item.sentence == sentence).unwrap();
            index.observe(&exposure);
        }
        assert!(index.counters_match());
        assert_eq!(index.rows(), Index::from_ground(&ground).rows());
        assert!(matches!(index.apply(&ground, "is the lamp not red"), DerivedApply::One(_)));
        index.retract(samples[0].0);
        assert!(index.counters_match());
        assert!(matches!(index.apply(&ground, "is the lamp not red"), DerivedApply::One(_)));
        index.retract(samples[1].0);
        assert!(index.counters_match());
        assert!(matches!(index.apply(&ground, "is the lamp not red"), DerivedApply::None));
        assert!(index.rows().is_empty());
    }
}
