//! v0.10.8 foundation harness.
//! A conflict stays in its own context.
//! An eligible attribute inside a contradicted compound is still said.
//! The 70,235 peak is a reservation, not a loaded reader.

use crate::brains::{BrainFramework, DoctorBrain, LibrarianBrain};
use crate::gate::ActiveResidual;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

pub const LEADING_READER: &str = "v0.9.4.7";
pub const LEADING_PARAMETERS: usize = 70_235;
const WIDE_BUDGET: usize = 200_000;
const TIGHT_BUDGET: usize = 50_000;
const CANONICAL_TOTAL: usize = 9_585;
const REPORT: &str = "maslow_v0108_foundation.json";
const LEDGER_FILE: &str = "maslow_v0108_ledger.json";
const WATCHED: [&str; 3] = [
    "maslow_v0947_reader.safetensors",
    "maslow_v0947_00000001_val.safetensors",
    "maslow_language.safetensors",
];
const ENTITIES: [&str; 5] = ["oak", "kettle", "river", "bell", "lamp"];
const ATTRS: [&str; 8] = ["hot", "cold", "open", "shut", "full", "empty", "loud", "quiet"];
const RELS: [&str; 3] = ["holds", "blocks", "follows"];
const CONTEXTS: [&str; 8] = ["dawn", "frost", "storm", "market", "kiln", "forge", "mill", "yard"];

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
struct Skeleton {
    entity: String,
    context: String,
    relation: String,
    outcome: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Decision {
    Reconstructed,
    Recognized,
    Missing,
    Qualified,
    Refused,
    Proposal,
    BudgetRefusal,
}

struct Step {
    decision: Decision,
    weights_loaded: bool,
    stored: bool,
    surface: String,
    conflict: String,
}

struct Ledger {
    records: Vec<Record>,
    by_identity: BTreeMap<String, usize>,
    by_entity: BTreeMap<String, Vec<usize>>,
    by_place: BTreeMap<String, Vec<usize>>,
    by_slot: BTreeMap<String, Vec<usize>>,
}

impl Ledger {
    fn from_records(records: Vec<Record>) -> Self {
        let mut ledger = Self { records, by_identity: BTreeMap::new(), by_entity: BTreeMap::new(), by_place: BTreeMap::new(), by_slot: BTreeMap::new() };
        ledger.reindex();
        ledger
    }

    fn reindex(&mut self) {
        self.by_identity.clear();
        self.by_entity.clear();
        self.by_place.clear();
        self.by_slot.clear();
        for index in 0..self.records.len() {
            self.index_at(index);
        }
    }

    fn index_at(&mut self, index: usize) {
        let record = &self.records[index];
        let identity = identity_record(record);
        let entity = record.entity.clone();
        let place = format!("{}|{}", record.entity, record.context);
        let slot = record_slot(record);
        self.by_identity.insert(identity, index);
        self.by_entity.entry(entity).or_default().push(index);
        self.by_place.entry(place).or_default().push(index);
        self.by_slot.entry(slot).or_default().push(index);
    }

    fn push(&mut self, record: Record) {
        self.records.push(record);
        self.index_at(self.records.len() - 1);
    }

    fn has(&self, entity: &str, context: &str, relation: &str, outcome: &str) -> bool {
        self.by_identity.contains_key(&format!("{entity}|{context}|{relation}|{outcome}"))
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Record {
    entity: String,
    context: String,
    relation: String,
    outcome: String,
    standing: String,
    evidence: Vec<String>,
    #[serde(default)]
    sources: Vec<String>,
    #[serde(default)]
    retractions: Vec<String>,
    /// Hash of a withdrawal capability. The document itself is not enough.
    #[serde(default)]
    seals: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Promotion {
    compositional_better: bool,
    active_within_baseline: bool,
    no_regression: bool,
    residual_ok: bool,
    refusal_preserved: bool,
}

#[derive(Serialize)]
struct Report {
    protocol_ok: bool,
    leading_reader: &'static str,
    promoted: bool,
    recognized_weight_loads: u64,
    compositional_weight_free: u32,
    compositional_total: u32,
    length_over_32_weight_free: u32,
    length_over_32_total: u32,
    cross_brain_same_skeleton: bool,
    retrieval_by_context: bool,
    negation_retrieved: bool,
    contradiction_refused: bool,
    unverified_refused: bool,
    ledger_reloaded: bool,
    attribute_families: bool,
    semantic_consistency: bool,
    ood_proposals: u32,
    ood_stored: u32,
    refusals_under_budget: u32,
    budget_requests: u32,
    peak_active_parameters: usize,
    parameter_peak_is: &'static str,
    reader_loaded: bool,
    wide_budget: usize,
    tight_budget: usize,
    residual_negative: bool,
    locked_reader_touched: bool,
    weights_loaded: u64,
    facts_stored_from_proposals: u32,
}

pub struct Structural {
    pub decision: &'static str,
    pub surface: String,
    pub conflict: String,
    pub weights_loaded: bool,
}

/// A fact the grammar did not parse. The document hash is still the source.
pub struct BoundClaim {
    pub entity: String,
    pub context: String,
    pub relation: String,
    pub outcome: String,
}

pub struct Session {
    ledger: Ledger,
    asks: u64,
}

impl Session {
    pub fn open() -> Self {
        Self { ledger: seed_ledger(), asks: 0 }
    }

    pub fn blank() -> Self {
        Self { ledger: Ledger::from_records(Vec::new()), asks: 0 }
    }

    pub fn asks(&self) -> u64 {
        self.asks
    }

    pub fn records(&self) -> usize {
        self.ledger.records.len()
    }

    pub fn ask(&mut self, sentence: &str) -> Option<Structural> {
        self.asks += 1;
        if let Some(found) = steps_query(&self.ledger, sentence) {
            return Some(found);
        }
        if let Some(found) = compose_query(&self.ledger, sentence) {
            return Some(found);
        }
        if let Some(found) = recall(&self.ledger, sentence) {
            if let Some(licensed) = rule_answer(&self.ledger, sentence, found.decision, 2) {
                return Some(licensed);
            }
            return Some(found);
        }
        if let Some(found) = relation_query(&self.ledger, sentence) {
            return Some(found);
        }
        if let Some(found) = loose_query(&self.ledger, sentence) {
            return Some(found);
        }
        bound_recall(&self.ledger, sentence)
    }

    /// The live rule uses two opposing witnesses. A floor of one is only a measurement.
    pub(crate) fn ask_floor(&mut self, sentence: &str, floor: usize) -> Option<Structural> {
        self.asks += 1;
        let Some(found) = recall(&self.ledger, sentence) else { return None };
        if let Some(licensed) = rule_answer(&self.ledger, sentence, found.decision, floor) {
            return Some(licensed);
        }
        Some(found)
    }

    pub fn admit_evidence(&mut self, sentence: &str) -> bool {
        self.admit_sourced(sentence, "structural")
    }

    pub fn admit_sourced(&mut self, sentence: &str, source: &str) -> bool {
        if source != "structural" {
            return false;
        }
        let Some(fact) = parse(sentence) else { return false };
        if fact.relation == "query" || source.is_empty() {
            return false;
        }
        let claim = render(&fact);
        let key = slot(&fact);
        if let Some(existing) = self.ledger.records.iter_mut().find(|record| {
            record.entity == fact.entity && record.context == fact.context && record.relation == fact.relation && record.outcome == fact.outcome
        }) {
            let same_source = existing.sources.iter().any(|found| found == source);
            let same_claim = existing.evidence.iter().any(|found| found == &claim);
            if same_source && same_claim {
                return false;
            }
            if !same_claim {
                existing.evidence.push(claim);
            }
            if !same_source {
                existing.sources.push(source.to_string());
            }
        } else {
            self.ledger.push(Record {
                entity: fact.entity,
                context: fact.context,
                relation: fact.relation,
                outcome: fact.outcome,
                standing: "unverified".into(),
                evidence: vec![claim],
                sources: vec![source.to_string()],
                retractions: Vec::new(),
                seals: Vec::new(),
            });
        }
        adjudicate_keys(&mut self.ledger, &BTreeSet::from([key]));
        true
    }

    /// A fact written straight into the ledger. The reader is not asked.
    pub fn supply_structural(&mut self, sentence: &str) -> bool {
        let Some(key) = self.push_structural(sentence) else { return false };
        adjudicate_keys(&mut self.ledger, &BTreeSet::from([key]));
        true
    }

    /// Write many ledger facts, then adjudicate each touched slot once.
    /// The final standing matches one-at-a-time admission. The reader is not asked.
    pub fn supply_many(&mut self, sentences: &[String]) -> usize {
        let mut keys = BTreeSet::new();
        let mut stored = 0usize;
        for sentence in sentences {
            if let Some(key) = self.push_structural(sentence) {
                keys.insert(key);
                stored += 1;
            }
        }
        adjudicate_keys(&mut self.ledger, &keys);
        stored
    }

    fn push_structural(&mut self, sentence: &str) -> Option<String> {
        let fact = parse(sentence)?;
        if fact.relation == "query" {
            return None;
        }
        if self.ledger.has(&fact.entity, &fact.context, &fact.relation, &fact.outcome) {
            return None;
        }
        let key = slot(&fact);
        let claim = render(&fact);
        self.ledger.push(Record {
            entity: fact.entity,
            context: fact.context,
            relation: fact.relation,
            outcome: fact.outcome,
            standing: "consistent".into(),
            evidence: vec![claim],
            sources: vec!["structural".into()],
            retractions: Vec::new(),
            seals: Vec::new(),
        });
        Some(key)
    }

    pub fn admit_neural(&mut self, entity: &str, context: &str, relation: &str, outcome: &str) -> bool {
        if !valid_field(entity) || !valid_field(context) || !valid_field(outcome) || (relation != "is" && relation != "is not") {
            return false;
        }
        if self.ledger.has(entity, context, relation, outcome) {
            return false;
        }
        let claim = render(&Skeleton { entity: entity.into(), context: context.into(), relation: relation.into(), outcome: outcome.into() });
        self.ledger.push(Record {
            entity: entity.into(),
            context: context.into(),
            relation: relation.into(),
            outcome: outcome.into(),
            standing: "unverified".into(),
            evidence: vec![claim],
            sources: vec!["neural".into()],
            retractions: Vec::new(),
            seals: Vec::new(),
        });
        let key = slot(&Skeleton { entity: entity.into(), context: context.into(), relation: relation.into(), outcome: outcome.into() });
        adjudicate_keys(&mut self.ledger, &BTreeSet::from([key]));
        true
    }

    /// One document. The returned capability is the only withdrawal authority.
    /// A copy of the document is not that authority. Trailing whitespace is not a new source.
    pub fn note_external(&mut self, bytes: &[u8]) -> Option<String> {
        let canonical = canonical_document(bytes)?;
        let source = format!("file:{}", sha256_hex(canonical.as_bytes()));
        let capability = fresh_capability();
        let seal = format!("{source} {}", sha256_hex(capability.as_bytes()));
        let mut changed = false;
        for line in canonical.lines() {
            if line.starts_with("retract ") {
                continue;
            }
            let Some(fact) = claim_of(line) else { continue };
            let claim = render(&fact);
            if let Some(existing) = self.ledger.records.iter_mut().find(|record| {
                record.entity == fact.entity && record.context == fact.context && record.relation == fact.relation && record.outcome == fact.outcome
            }) {
                if !existing.evidence.contains(&claim) {
                    existing.evidence.push(claim);
                }
                if !existing.sources.iter().any(|found| found == &source) {
                    existing.sources.push(source.clone());
                    existing.seals.push(seal.clone());
                    changed = true;
                }
            } else {
                self.ledger.push(Record {
                    entity: fact.entity,
                    context: fact.context,
                    relation: fact.relation,
                    outcome: fact.outcome,
                    standing: "unverified".into(),
                    evidence: vec![claim],
                    sources: vec![source.clone()],
                    retractions: Vec::new(),
                    seals: vec![seal.clone()],
                });
                changed = true;
            }
        }
        if !changed {
            return None;
        }
        let mut keys = BTreeSet::new();
        for line in canonical.lines() {
            if let Some(fact) = claim_of(line) {
                keys.insert(slot(&fact));
            }
        }
        adjudicate_keys(&mut self.ledger, &keys);
        Some(capability)
    }

    /// A reworded copy of a stored claim is an alias. It is not another witness.
    /// A document that states a new claim is admitted as an observation.
    pub fn note_observation(&mut self, bytes: &[u8]) -> Option<String> {
        let canonical = canonical_document(bytes)?;
        let mut seen = false;
        let mut novel = false;
        let mut reformatted = false;
        for line in canonical.lines() {
            let Some(fact) = claim_of(line) else { continue };
            seen = true;
            if self.ledger.has(&fact.entity, &fact.context, &fact.relation, &fact.outcome) {
                if line != render(&fact) {
                    reformatted = true;
                }
            } else {
                novel = true;
            }
        }
        if !seen {
            return None;
        }
        if !novel && reformatted {
            for line in canonical.lines() {
                if let Some(fact) = claim_of(line) {
                    self.note_alias(&fact.entity, &fact.context, &fact.relation, &fact.outcome, line);
                }
            }
            self.stamp_source(bytes);
            return None;
        }
        let admitted = self.note_external(bytes);
        if admitted.is_some() {
            self.stamp_source(bytes);
        }
        admitted
    }

    fn stamp_source(&mut self, bytes: &[u8]) {
        let Some(canonical) = canonical_document(bytes) else { return };
        let marks: Vec<String> = canonical.lines().filter_map(|line| line.strip_prefix("source ").map(|id| format!("source {id}"))).collect();
        if marks.is_empty() {
            return;
        }
        for line in canonical.lines() {
            let Some(fact) = claim_of(line) else { continue };
            let Some(record) = self.ledger.records.iter_mut().find(|record| {
                record.entity == fact.entity && record.context == fact.context && record.relation == fact.relation && record.outcome == fact.outcome
            }) else { continue };
            for mark in &marks {
                if !record.evidence.contains(mark) {
                    record.evidence.push(mark.clone());
                }
            }
        }
    }

    pub fn source_marks(&self, entity: &str) -> Vec<String> {
        let mut marks = BTreeSet::new();
        for record in &self.ledger.records {
            if record.entity != entity {
                continue;
            }
            for line in &record.evidence {
                if let Some(id) = line.strip_prefix("source ") {
                    marks.insert(id.to_string());
                }
            }
        }
        marks.into_iter().collect()
    }

    /// Keep a rule whose support is the named discovery entities and two observation documents.
    /// The documents are not a restatement of the rule.
    pub fn retain_observed(&mut self, when: &str, then: &str, basis: &[String], documents: &[&[u8]]) -> bool {
        if basis.len() < 2 {
            return false;
        }
        self.push_rule(when, then, basis.iter().map(|entity| format!("basis {entity}")).collect(), documents)
    }

    /// Keep a rule with the discovery entities and the held-out entities that validated it.
    /// The documents are provenance. They are not an independent source, and they are not the rule.
    pub fn retain_screened(&mut self, when: &str, then: &str, basis: &[String], validators: &[String], documents: &[&[u8]]) -> bool {
        if basis.len() < 2 || validators.len() < 2 || basis.iter().any(|entity| validators.iter().any(|other| other == entity)) {
            return false;
        }
        let mut evidence: Vec<String> = basis.iter().map(|entity| format!("basis {entity}")).collect();
        evidence.extend(validators.iter().map(|entity| format!("validate {entity}")));
        self.push_rule(when, then, evidence, documents)
    }

    fn push_rule(&mut self, when: &str, then: &str, evidence: Vec<String>, documents: &[&[u8]]) -> bool {
        if documents.len() < 2 || when.is_empty() || then.is_empty() || evidence.is_empty() || self.ledger.has("kept", when, "rule", then) {
            return false;
        }
        let mut provenance = Vec::new();
        for bytes in documents {
            let Some(canonical) = canonical_document(bytes) else { return false };
            provenance.push(format!("file:{}", sha256_hex(canonical.as_bytes())));
        }
        provenance.sort();
        provenance.dedup();
        if provenance.len() < 2 {
            return false;
        }
        self.ledger.push(Record {
            entity: "kept".into(),
            context: when.into(),
            relation: "rule".into(),
            outcome: then.into(),
            standing: "consistent".into(),
            evidence,
            sources: provenance,
            retractions: Vec::new(),
            seals: Vec::new(),
        });
        let key = slot(&Skeleton { entity: "kept".into(), context: when.into(), relation: "rule".into(), outcome: then.into() });
        adjudicate_keys(&mut self.ledger, &BTreeSet::from([key]));
        true
    }

    /// Store claims the grammar does not parse. The source is the document hash.
    /// The same bytes are not a second witness. Withdrawal still requires the returned capability.
    pub fn note_bound(&mut self, bytes: &[u8], claims: &[BoundClaim]) -> Option<String> {
        if claims.is_empty() {
            return None;
        }
        let canonical = canonical_document(bytes)?;
        let source = format!("file:{}", sha256_hex(canonical.as_bytes()));
        let capability = fresh_capability();
        let seal = format!("{source} {}", sha256_hex(capability.as_bytes()));
        let mut changed = false;
        for fact in claims {
            if fact.entity.is_empty() || fact.relation.is_empty() || fact.outcome.is_empty() {
                continue;
            }
            let skeleton = Skeleton { entity: fact.entity.clone(), context: fact.context.clone(), relation: fact.relation.clone(), outcome: fact.outcome.clone() };
            let claim = render(&skeleton);
            if let Some(existing) = self.ledger.records.iter_mut().find(|record| {
                record.entity == skeleton.entity && record.context == skeleton.context && record.relation == skeleton.relation && record.outcome == skeleton.outcome
            }) {
                if !existing.evidence.contains(&claim) {
                    existing.evidence.push(claim);
                }
                if !existing.sources.iter().any(|found| found == &source) {
                    existing.sources.push(source.clone());
                    existing.seals.push(seal.clone());
                    changed = true;
                }
            } else {
                self.ledger.push(Record {
                    entity: skeleton.entity,
                    context: skeleton.context,
                    relation: skeleton.relation,
                    outcome: skeleton.outcome,
                    standing: "unverified".into(),
                    evidence: vec![claim],
                    sources: vec![source.clone()],
                    retractions: Vec::new(),
                    seals: vec![seal.clone()],
                });
                changed = true;
            }
        }
        if !changed {
            return None;
        }
        let keys = claims
            .iter()
            .map(|fact| slot(&Skeleton { entity: fact.entity.clone(), context: fact.context.clone(), relation: fact.relation.clone(), outcome: fact.outcome.clone() }))
            .collect();
        adjudicate_keys(&mut self.ledger, &keys);
        Some(capability)
    }

    /// Remember a sentence that already parsed to a stored claim. This does not add a witness.
    pub fn note_alias(&mut self, entity: &str, context: &str, relation: &str, outcome: &str, line: &str) -> bool {
        let line = line.split_whitespace().collect::<Vec<_>>().join(" ");
        if line.is_empty() {
            return false;
        }
        let Some(record) = self.ledger.records.iter_mut().find(|record| record.entity == entity && record.context == context && record.relation == relation && record.outcome == outcome) else {
            return false;
        };
        if record.evidence.contains(&line) {
            return false;
        }
        record.evidence.push(line);
        true
    }

    /// Withdrawal requires the capability returned when the document was admitted.
    pub fn withdraw(&mut self, bytes: &[u8], capability: &str) -> bool {
        if capability.is_empty() {
            return false;
        }
        let Some(canonical) = canonical_document(bytes) else { return false };
        let source = format!("file:{}", sha256_hex(canonical.as_bytes()));
        let seal = format!("{source} {}", sha256_hex(capability.as_bytes()));
        let mut changed = false;
        for record in &mut self.ledger.records {
            let holds = record.sources.iter().any(|found| found == &source) && record.seals.iter().any(|found| found == &seal);
            if holds && !record.retractions.iter().any(|found| found == &source) {
                record.retractions.push(source.clone());
                changed = true;
            }
        }
        if !changed {
            return false;
        }
        let mut keys = BTreeSet::new();
        for record in &self.ledger.records {
            if record.retractions.iter().any(|found| found == &source) {
                keys.insert(record_slot(record));
            }
        }
        adjudicate_keys(&mut self.ledger, &keys);
        true
    }

    pub fn admit_proposal(&mut self, entity: &str, context: &str, relation: &str, outcome: &str, origin: &str) -> bool {
        if origin.is_empty() {
            return false;
        }
        if self.ledger.has(entity, context, relation, outcome) {
            return false;
        }
        self.ledger.push(Record {
            entity: entity.into(),
            context: context.into(),
            relation: relation.into(),
            outcome: outcome.into(),
            standing: "unverified".into(),
            evidence: vec![origin.to_string()],
            sources: Vec::new(),
            retractions: Vec::new(),
            seals: Vec::new(),
        });
        true
    }

    /// Keep a neural reading that two pointers already agreed on.
    /// The sentence is not parsed. A parser hit is refused. This does not correct the fields.
    pub fn carry_agreed(&mut self, entity: &str, context: &str, relation: &str, outcome: &str, sentence: &str) -> bool {
        let sentence = sentence.split_whitespace().collect::<Vec<_>>().join(" ");
        if sentence.is_empty() || parse(&sentence).is_some() {
            return false;
        }
        if !valid_field(entity) || !valid_field(context) || !valid_field(outcome) || (relation != "is" && relation != "is not") {
            return false;
        }
        let rendered = render(&Skeleton { entity: entity.into(), context: context.into(), relation: relation.into(), outcome: outcome.into() });
        if let Some(record) = self.ledger.records.iter_mut().find(|record| record.entity == entity && record.context == context && record.relation == relation && record.outcome == outcome) {
            if !record.sources.iter().any(|source| source == "neural") {
                return false;
            }
            if !record.sources.iter().any(|source| source == "agreed") {
                record.sources.push("agreed".into());
            }
            if !record.evidence.iter().any(|line| line == &sentence) {
                record.evidence.push(sentence);
            }
        } else {
            self.ledger.push(Record {
                entity: entity.into(),
                context: context.into(),
                relation: relation.into(),
                outcome: outcome.into(),
                standing: "unverified".into(),
                evidence: vec![rendered, sentence],
                sources: vec!["neural".into(), "agreed".into()],
                retractions: Vec::new(),
                seals: Vec::new(),
            });
        }
        let key = slot(&Skeleton { entity: entity.into(), context: context.into(), relation: relation.into(), outcome: outcome.into() });
        adjudicate_keys(&mut self.ledger, &BTreeSet::from([key]));
        self.standing(entity, context, relation, outcome) == Some("consistent")
    }

    pub fn separating_context(&self, entity: &str, when_key: &str, then_key: &str, supporters: &[String]) -> bool {
        let when: Vec<Clause> = when_key.split('+').filter_map(decode_clause).collect();
        let Some(then) = decode_clause(then_key) else { return false };
        let held: Vec<&str> = supporters.iter().map(String::as_str).collect();
        separating_context(&self.ledger, entity, &when, &then, &held)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        save_ledger(&self.ledger, path)
    }

    pub fn load(path: &Path) -> Result<Self> {
        Ok(Self { ledger: load_ledger(path)?, asks: 0 })
    }

    pub fn standing(&self, entity: &str, context: &str, relation: &str, outcome: &str) -> Option<&str> {
        self.ledger.by_identity.get(&format!("{entity}|{context}|{relation}|{outcome}")).map(|index| self.ledger.records[*index].standing.as_str())
    }

    /// File witnesses that have not been retracted. A structural source is not counted.
    pub fn live_witnesses(&self, entity: &str, context: &str, relation: &str, outcome: &str) -> usize {
        let Some(index) = self.ledger.by_identity.get(&format!("{entity}|{context}|{relation}|{outcome}")) else {
            return 0;
        };
        let record = &self.ledger.records[*index];
        record.sources.iter().filter(|source| source.starts_with("file:") && !record.retractions.contains(source)).count()
    }

    pub fn kept_evidence(&self, entity: &str, context: &str, relation: &str, outcome: &str) -> Vec<String> {
        self.ledger
            .records
            .iter()
            .find(|record| record.entity == entity && record.context == context && record.relation == relation && record.outcome == outcome)
            .map(|record| record.evidence.clone())
            .unwrap_or_default()
    }

    pub fn neural_facts(&self) -> Vec<(String, String, String, String, String)> {
        self.ledger
            .records
            .iter()
            .filter(|record| record.sources.iter().any(|source| source == "neural"))
            .map(|record| (record.entity.clone(), record.context.clone(), record.relation.clone(), record.outcome.clone(), record.standing.clone()))
            .collect()
    }

    pub fn record_count(&self) -> usize {
        self.ledger.records.len()
    }

    pub fn facts(&self) -> Vec<(String, String, String, String, String)> {
        self.ledger
            .records
            .iter()
            .map(|record| (record.entity.clone(), record.context.clone(), record.relation.clone(), record.outcome.clone(), record.standing.clone()))
            .collect()
    }

    pub fn standing_counts(&self) -> (usize, usize, usize, usize) {
        let mut consistent = 0usize;
        let mut contradicted = 0usize;
        let mut unverified = 0usize;
        let mut retracted = 0usize;
        for record in &self.ledger.records {
            match record.standing.as_str() {
                "consistent" => consistent += 1,
                "contradicted" => contradicted += 1,
                "unverified" => unverified += 1,
                "retracted" => retracted += 1,
                _ => {}
            }
        }
        (consistent, contradicted, unverified, retracted)
    }

    pub fn inventory(&self) -> String {
        let mut lines: Vec<String> = self
            .ledger
            .records
            .iter()
            .map(|record| {
                format!(
                    "{}|{}|{}|{}|{}|{}|{}|{}|{}",
                    record.entity,
                    record.context,
                    record.relation,
                    record.outcome,
                    record.standing,
                    record.evidence.join(","),
                    record.sources.join(","),
                    record.retractions.join(","),
                    record.seals.join(",")
                )
            })
            .collect();
        lines.sort();
        sha256_hex(lines.join("\n").as_bytes())
    }

    pub fn neural_state(&self) -> Option<(String, String)> {
        let record = self.ledger.records.iter().find(|record| record.sources.iter().any(|source| source == "neural"))?;
        let surface = if record.standing == "consistent" { render_record(record) } else { String::new() };
        Some((record.standing.clone(), surface))
    }
}

fn adjudicate(records: &mut [Record]) {
    let mut by_slot: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (index, record) in records.iter().enumerate() {
        by_slot.entry(record_slot(record)).or_default().push(index);
    }
    let keys: BTreeSet<String> = by_slot.keys().cloned().collect();
    let members: Vec<usize> = (0..records.len()).collect();
    for key in &keys {
        let slot_members = by_slot.get(key).cloned().unwrap_or_default();
        restamp_members(records, key, &slot_members);
    }
    judge_claims(records, &members);
    oppose_bound(records);
    mark_retracted(records, &members);
}

fn adjudicate_keys(ledger: &mut Ledger, keys: &BTreeSet<String>) {
    let planned: Vec<(String, Vec<usize>)> = keys.iter().filter_map(|key| ledger.by_slot.get(key).map(|members| (key.clone(), members.clone()))).collect();
    let mut members = Vec::new();
    for (_, slot_members) in &planned {
        members.extend(slot_members.iter().copied());
    }
    for (key, slot_members) in &planned {
        restamp_members(&mut ledger.records, key, slot_members);
    }
    judge_claims(&mut ledger.records, &members);
    oppose_bound(&mut ledger.records);
    mark_retracted(&mut ledger.records, &members);
}

fn mark_retracted(records: &mut [Record], members: &[usize]) {
    for index in members {
        if retracted(&records[*index]) {
            records[*index].standing = "retracted".into();
        }
    }
}

fn judge_claims(records: &mut [Record], members: &[usize]) {
    let mut seen: Vec<usize> = members.to_vec();
    for index in color_family_mates(records, members) {
        if !seen.contains(&index) {
            seen.push(index);
        }
    }
    let members = seen.as_slice();
    let mut groups: BTreeMap<(String, String, String), Vec<usize>> = BTreeMap::new();
    for index in members {
        let record = &records[*index];
        if record.relation != "is" && record.relation != "is not" {
            continue;
        }
        let Some(family) = attribute_family(&record.outcome) else { continue };
        groups.entry((record.entity.clone(), record.context.clone(), family.to_string())).or_default().push(*index);
    }
    for indices in groups.values() {
        let active: Vec<usize> = indices.iter().copied().filter(|index| !retracted(&records[*index])).collect();
        let mut asserted = BTreeSet::new();
        let mut denied = BTreeSet::new();
        for index in &active {
            if records[*index].relation == "is not" {
                denied.insert(records[*index].outcome.clone());
            } else {
                asserted.insert(records[*index].outcome.clone());
            }
        }
        let conflict = asserted.len() > 1 || asserted.iter().any(|value| denied.contains(value));
        for index in indices {
            if retracted(&records[*index]) {
                records[*index].standing = "retracted".into();
                continue;
            }
            if conflict {
                records[*index].standing = "contradicted".into();
                continue;
            }
            if records[*index].evidence.iter().any(|sentence| parse(sentence).is_some()) {
                continue;
            }
            let files = records[*index].sources.iter().filter(|source| source.starts_with("file:") && !records[*index].retractions.contains(source)).count();
            let neural = records[*index].sources.iter().any(|source| source == "neural" && !records[*index].retractions.contains(source));
            let agreed = records[*index].sources.iter().any(|source| source == "agreed" && !records[*index].retractions.contains(source));
            records[*index].standing = if (neural && (files >= 1 || agreed)) || files >= 2 { "consistent".into() } else { "unverified".into() };
        }
    }
}

fn color_family_mates(records: &[Record], members: &[usize]) -> Vec<usize> {
    let mut mates = Vec::new();
    for index in members {
        let record = &records[*index];
        if record.relation != "is" && record.relation != "is not" {
            continue;
        }
        let Some(family) = attribute_family(&record.outcome) else { continue };
        for (other, candidate) in records.iter().enumerate() {
            if other == *index || mates.contains(&other) || members.contains(&other) {
                continue;
            }
            if candidate.entity == record.entity
                && candidate.context == record.context
                && (candidate.relation == "is" || candidate.relation == "is not")
                && attribute_family(&candidate.outcome) == Some(family)
            {
                mates.push(other);
            }
        }
    }
    mates
}

fn fresh_capability() -> String {
    use rand::RngCore;
    let mut bytes = [0u8; 32];
    rand::rngs::OsRng.fill_bytes(&mut bytes);
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn retracted(record: &Record) -> bool {
    !record.sources.is_empty() && record.sources.iter().all(|source| record.retractions.contains(source))
}

pub(crate) fn canonical_document(bytes: &[u8]) -> Option<String> {
    let text = std::str::from_utf8(bytes).ok()?;
    let lines: Vec<String> = text.lines().map(|line| line.split_whitespace().collect::<Vec<_>>().join(" ")).filter(|line| !line.is_empty()).collect();
    if lines.is_empty() {
        None
    } else {
        Some(lines.join("\n"))
    }
}

fn record_slot(record: &Record) -> String {
    slot(&Skeleton { entity: record.entity.clone(), context: record.context.clone(), relation: record.relation.clone(), outcome: record.outcome.clone() })
}

fn restamp_members(records: &mut [Record], key: &str, members: &[usize]) {
    let mut group = Vec::new();
    let mut evidence: Vec<(String, Skeleton)> = Vec::new();
    for index in members {
        for sentence in &records[*index].evidence {
            let Some(fact) = parse(sentence) else { continue };
            if fact.relation != "query" && slot(&fact) == key {
                group.push(fact.clone());
            }
            evidence.push((sentence.clone(), fact));
        }
    }
    for index in members {
        let supports = support_from(&evidence, &records[*index]);
        let record = &mut records[*index];
        if supports == 0 {
            if record.standing != "contradicted" {
                record.standing = witness_standing(record);
            }
            continue;
        }
        let kept_unverified = record.standing == "unverified";
        let sources = source_count(record);
        let computed = record_standing(
            &Skeleton { entity: record.entity.clone(), context: record.context.clone(), relation: record.relation.clone(), outcome: record.outcome.clone() },
            &group,
        );
        record.standing = standing_after(kept_unverified, sources, &computed);
    }
}

fn support_from(evidence: &[(String, Skeleton)], record: &Record) -> usize {
    let mut seen = BTreeSet::new();
    for (sentence, fact) in evidence {
        if evidence_supports(fact, record) {
            seen.insert(sentence.clone());
        }
    }
    seen.len()
}

fn standing_after(kept_unverified: bool, sources: usize, computed: &str) -> String {
    if computed == "contradicted" {
        "contradicted".to_string()
    } else if kept_unverified && sources >= 2 {
        "consistent".to_string()
    } else if kept_unverified {
        "unverified".to_string()
    } else {
        computed.to_string()
    }
}

fn witness_standing(record: &Record) -> String {
    if retracted(record) {
        "retracted".into()
    } else if live_files(record) >= 2 {
        "consistent".into()
    } else {
        "unverified".into()
    }
}

fn live_files(record: &Record) -> usize {
    record.sources.iter().filter(|source| source.starts_with("file:") && !record.retractions.iter().any(|found| found == *source)).count()
}

fn opposed(relation: &str) -> Option<&'static str> {
    match relation {
        "conducts" => Some("does-not-conduct"),
        "does-not-conduct" => Some("conducts"),
        "holds-heat" => Some("sheds-heat"),
        "sheds-heat" => Some("holds-heat"),
        _ => None,
    }
}

fn oppose_bound(records: &mut [Record]) {
    let live: Vec<usize> = records.iter().map(live_files).collect();
    let mut by_key = BTreeMap::new();
    for (index, record) in records.iter().enumerate() {
        by_key.insert((record.entity.clone(), record.context.clone(), record.relation.clone(), record.outcome.clone()), live[index]);
    }
    for index in 0..records.len() {
        let Some(other) = opposed(&records[index].relation) else { continue };
        let opposed_live = by_key.get(&(records[index].entity.clone(), records[index].context.clone(), other.to_string(), records[index].outcome.clone())).copied().unwrap_or(0);
        if opposed_live < 2 && records[index].standing == "contradicted" {
            records[index].standing = witness_standing(&records[index]);
        }
    }
    let mut contested = Vec::new();
    for index in 0..records.len() {
        let Some(other) = opposed(&records[index].relation) else { continue };
        if live[index] < 2 {
            continue;
        }
        let opposed_live = by_key.get(&(records[index].entity.clone(), records[index].context.clone(), other.to_string(), records[index].outcome.clone())).copied().unwrap_or(0);
        if opposed_live >= 2 {
            contested.push(index);
        }
    }
    for index in contested {
        if !retracted(&records[index]) {
            records[index].standing = "contradicted".into();
        }
    }
}

fn source_count(record: &Record) -> usize {
    record.sources.iter().collect::<BTreeSet<_>>().len()
}

fn valid_field(value: &str) -> bool {
    !value.is_empty() && value != "none" && !value.starts_with("unmapped")
}

fn claim_of(line: &str) -> Option<Skeleton> {
    if let Some(fact) = parse(line) {
        if fact.relation != "query" {
            return Some(fact);
        }
    }
    let words: Vec<&str> = line.split_whitespace().collect();
    let entity = |word: &str| ["sky", "grass", "snow", "coal", "sun"].contains(&word);
    let value = |word: &str| attribute_family(word).is_some();
    let context = |word: &str| ["day", "night", "clouds", "sunset"].contains(&word);
    match words.as_slice() {
        [e, "is", "not", v, "at", c] if entity(e) && value(v) && context(c) => Some(skeleton(e, c, "is not", v)),
        [e, "is", v, "at", c] if entity(e) && value(v) && context(c) => Some(skeleton(e, c, "is", v)),
        _ => open_copula(words.as_slice()),
    }
}

/// A document line the closed lists do not name. The fields come from the line, not from a caller-supplied claim.
/// One leading "the" is not part of the name. Any other wording is not read.
fn open_copula(words: &[&str]) -> Option<Skeleton> {
    let token = |word: &str| {
        let closed = ["is", "not", "at", "what", "the", "a", "an", "and"];
        word.len() >= 2 && word.bytes().all(|byte| byte.is_ascii_lowercase()) && !closed.contains(&word)
    };
    let body = if words.first() == Some(&"the") { &words[1..] } else { words };
    match body {
        [e, "is", "not", v, "at", c] if token(e) && token(v) && token(c) && e != v && e != c => Some(skeleton(e, c, "is not", v)),
        [e, "is", v, "at", c] if token(e) && token(v) && token(c) && e != v && v != c => Some(skeleton(e, c, "is", v)),
        _ => None,
    }
}

pub(crate) fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut state = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut message = data.to_vec();
    message.push(0x80);
    while (message.len() % 64) != 56 {
        message.push(0);
    }
    message.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in message.chunks(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([chunk[i * 4], chunk[i * 4 + 1], chunk[i * 4 + 2], chunk[i * 4 + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let mut a: u32 = state[0];
        let mut b: u32 = state[1];
        let mut c: u32 = state[2];
        let mut d: u32 = state[3];
        let mut e: u32 = state[4];
        let mut f: u32 = state[5];
        let mut g: u32 = state[6];
        let mut h: u32 = state[7];
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, add) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *slot = (*slot).wrapping_add(add);
        }
    }
    state.iter().map(|word| format!("{word:08x}")).collect()
}

fn relation_query(ledger: &Ledger, sentence: &str) -> Option<Structural> {
    let words: Vec<&str> = sentence.split_whitespace().collect();
    let (entity, relation, context) = match words.as_slice() {
        ["what", "does", entity, relation, "at", context] if named_entity(entity) && known_relation(relation) && CONTEXTS.contains(context) => (*entity, *relation, *context),
        ["what", "does", entity, relation] if named_entity(entity) && known_relation(relation) => (*entity, *relation, ""),
        _ => return None,
    };
    let indexes = if context.is_empty() {
        ledger.by_entity.get(entity).cloned().unwrap_or_default()
    } else {
        ledger.by_place.get(&format!("{entity}|{context}")).cloned().unwrap_or_default()
    };
    let said: Vec<String> = indexes
        .iter()
        .filter(|index| {
            let record = &ledger.records[**index];
            record.relation == relation && record.context == context && record.standing == "consistent"
        })
        .map(|index| render_record(&ledger.records[*index]))
        .collect();
    if said.is_empty() {
        let blocked = indexes.iter().any(|index| {
            let record = &ledger.records[*index];
            record.relation == relation && record.context == context && record.standing != "consistent"
        });
        let decision = if blocked { "refused" } else { "missing" };
        return Some(Structural { decision, surface: String::new(), conflict: String::new(), weights_loaded: false });
    }
    let decision = if said.len() == 1 { "reconstructed" } else { "qualified" };
    Some(Structural { decision, surface: said.join("; "), conflict: String::new(), weights_loaded: false })
}

fn known_relation(relation: &str) -> bool {
    !relation.is_empty() && relation.split('+').all(|part| RELS.contains(&part))
}

fn bound_recall(ledger: &Ledger, sentence: &str) -> Option<Structural> {
    let consistent: Vec<&Record> = ledger.records.iter().filter(|record| record.standing == "consistent").collect();
    for record in &consistent {
        let surface = render_record(record);
        if sentence == surface || record.evidence.iter().any(|line| line == sentence) {
            let shown = if sentence == surface { surface } else { sentence.to_string() };
            return Some(Structural { decision: "reconstructed", surface: shown, conflict: String::new(), weights_loaded: false });
        }
    }
    let words: Vec<&str> = sentence.split_whitespace().collect();
    let ["what", "is", entity] = words.as_slice() else { return None };
    let hits: Vec<&Record> = consistent.into_iter().filter(|record| record.entity == *entity && record.relation == "is" && record.context.is_empty()).collect();
    if hits.len() != 1 {
        return None;
    }
    Some(Structural { decision: "reconstructed", surface: render_record(hits[0]), conflict: String::new(), weights_loaded: false })
}

fn loose_query(ledger: &Ledger, sentence: &str) -> Option<Structural> {
    let words: Vec<&str> = sentence.split_whitespace().collect();
    let (entity, context) = match words.as_slice() {
        ["what", "is", entity, "at", context] => (*entity, *context),
        ["what", "is", entity] => (*entity, ""),
        _ => return None,
    };
    let matched: Vec<&Record> = if context.is_empty() {
        ledger.by_entity.get(entity).map(|indexes| indexes.iter().map(|index| &ledger.records[*index]).collect()).unwrap_or_default()
    } else {
        ledger.by_place.get(&format!("{entity}|{context}")).map(|indexes| indexes.iter().map(|index| &ledger.records[*index]).collect()).unwrap_or_default()
    };
    if matched.is_empty() {
        if let Some(found) = bound_recall(ledger, sentence) {
            return Some(found);
        }
        return Some(Structural { decision: "missing", surface: String::new(), conflict: String::new(), weights_loaded: false });
    }
    let said: Vec<String> = matched.iter().filter(|record| record.standing == "consistent" && (record.relation == "is" || record.relation == "is not")).map(|record| render_record(record)).collect();
    if said.is_empty() {
        return Some(Structural { decision: "refused", surface: String::new(), conflict: String::new(), weights_loaded: false });
    }
    let conflict = conflict_note(ledger, entity, context);
    let decision = if said.len() == 1 { "reconstructed" } else { "qualified" };
    Some(Structural { decision, surface: said.join("; "), conflict, weights_loaded: false })
}

/// A sentence the grammar can read against the seeded ledger. `None` means no weights were touched.
pub fn structural_recall(sentence: &str) -> Option<Structural> {
    recall(&seed_ledger(), sentence)
}

/// A retained rule can answer a missing question. The answer is not written into the ledger.
fn rule_answer(ledger: &Ledger, sentence: &str, decision: &str, floor: usize) -> Option<Structural> {
    if decision != "missing" && decision != "recognized" {
        return None;
    }
    let lines = licensed_at(ledger, floor);
    if lines.is_empty() {
        return None;
    }
    let sentence = sentence.split_whitespace().collect::<Vec<_>>().join(" ");
    let words: Vec<&str> = sentence.split_whitespace().collect();
    let picked: Vec<String> = match (decision, words.as_slice()) {
        ("missing", ["what", "is", entity, "at", context]) => lines
            .iter()
            .filter(|(line, then)| line.starts_with(&format!("{entity} ")) && then.context == *context)
            .map(|(line, _)| line.clone())
            .collect(),
        ("missing", ["what", "is", entity]) => lines
            .iter()
            .filter(|(line, then)| line.starts_with(&format!("{entity} ")) && then.context.is_empty())
            .map(|(line, _)| line.clone())
            .collect(),
        ("recognized", _) => lines.into_iter().filter(|(line, _)| line == &sentence).map(|(line, _)| line).collect(),
        _ => return None,
    };
    if picked.len() != 1 {
        return None;
    }
    Some(Structural { decision: "licensed", surface: picked[0].clone(), conflict: String::new(), weights_loaded: false })
}

#[derive(Clone)]
struct Clause {
    relation: String,
    context: String,
    outcome: String,
}

fn licensed_at(ledger: &Ledger, floor: usize) -> Vec<(String, Clause)> {
    let entities: BTreeSet<&str> = ledger.records.iter().filter(|record| record.relation != "rule").map(|record| record.entity.as_str()).collect();
    let mut lines = Vec::new();
    for record in &ledger.records {
        if record.relation != "rule" || live_files(record) < 2 {
            continue;
        }
        let when: Vec<Clause> = record.context.split('+').filter_map(decode_clause).collect();
        let Some(then) = decode_clause(&record.outcome) else { continue };
        if when.len() < 2 {
            continue;
        }
        let basis: Vec<&str> = record.evidence.iter().filter_map(|line| line.strip_prefix("basis ")).collect();
        if !basis.is_empty() && basis.iter().any(|entity| !pattern_held(ledger, entity, &when, &then)) {
            continue;
        }
        let validated: Vec<&str> = record.evidence.iter().filter_map(|line| line.strip_prefix("validate ")).collect();
        if !validated.is_empty() && validated.iter().any(|entity| !pattern_held(ledger, entity, &when, &then)) {
            continue;
        }
        if !validated.is_empty() && entities.iter().any(|entity| !basis.contains(entity) && !validated.contains(entity) && contradicts_at(ledger, entity, &when, &then, floor, &validated)) {
            continue;
        }
        for entity in &entities {
            if when.iter().all(|clause| clause_held(ledger, entity, clause)) && !clause_held(ledger, entity, &then) && !clause_blocked(ledger, entity, &then) {
                lines.push((speak_clause(entity, &then), then.clone()));
            }
        }
    }
    lines.sort_by(|left, right| left.0.cmp(&right.0));
    lines.dedup_by(|left, right| left.0 == right.0);
    lines
}

fn pattern_held(ledger: &Ledger, entity: &str, when: &[Clause], then: &Clause) -> bool {
    when.iter().all(|clause| clause_held(ledger, entity, clause)) && clause_held(ledger, entity, then)
}

fn contradicts_at(ledger: &Ledger, entity: &str, when: &[Clause], then: &Clause, floor: usize, supporters: &[&str]) -> bool {
    if !(when.iter().all(|clause| clause_held(ledger, entity, clause)) && clause_blocked_at(ledger, entity, then, floor)) {
        return false;
    }
    !separating_context(ledger, entity, when, then, supporters)
}

/// An extra context excuses opposition only when no validator carries that same atom.
fn separating_context(ledger: &Ledger, entity: &str, when: &[Clause], then: &Clause, supporters: &[&str]) -> bool {
    if supporters.is_empty() {
        return false;
    }
    let mut contexts = BTreeSet::new();
    for clause in when {
        contexts.insert(clause.context.as_str());
    }
    contexts.insert(then.context.as_str());
    ledger.records.iter().filter(|record| record.entity == entity && record.relation != "rule" && !contexts.contains(record.context.as_str()) && live_files(record) >= 2).any(|extra| {
        supporters.iter().all(|supporter| !atom_held(ledger, supporter, &extra.context, &extra.relation, &extra.outcome))
    })
}

fn atom_held(ledger: &Ledger, entity: &str, context: &str, relation: &str, outcome: &str) -> bool {
    let Some(index) = ledger.by_identity.get(&format!("{entity}|{context}|{relation}|{outcome}")) else {
        return false;
    };
    live_files(&ledger.records[*index]) >= 2
}

fn clause_held(ledger: &Ledger, entity: &str, clause: &Clause) -> bool {
    let Some(index) = ledger.by_identity.get(&format!("{entity}|{}|{}|{}", clause.context, clause.relation, clause.outcome)) else {
        return false;
    };
    live_files(&ledger.records[*index]) >= 2 && !clause_blocked(ledger, entity, clause)
}

fn clause_blocked(ledger: &Ledger, entity: &str, clause: &Clause) -> bool {
    clause_blocked_at(ledger, entity, clause, 2)
}

fn clause_blocked_at(ledger: &Ledger, entity: &str, clause: &Clause, floor: usize) -> bool {
    if let Some(relation) = opposed_relation(&clause.relation) {
        if let Some(index) = ledger.by_identity.get(&format!("{entity}|{}|{relation}|{}", clause.context, clause.outcome)) {
            if live_files(&ledger.records[*index]) >= floor {
                return true;
            }
        }
    }
    let Some(family) = attribute_family(&clause.outcome) else { return false };
    if clause.relation != "is" && clause.relation != "is not" {
        return false;
    }
    let Some(indexes) = ledger.by_place.get(&format!("{entity}|{}", clause.context)) else { return false };
    indexes.iter().any(|index| {
        let record = &ledger.records[*index];
        record.relation == "is" && record.outcome != clause.outcome && attribute_family(&record.outcome) == Some(family) && live_files(record) >= floor
    })
}

fn opposed_relation(relation: &str) -> Option<&'static str> {
    match relation {
        "is" => Some("is not"),
        "is not" => Some("is"),
        "conducts" => Some("does-not-conduct"),
        "does-not-conduct" => Some("conducts"),
        "holds-heat" => Some("sheds-heat"),
        "sheds-heat" => Some("holds-heat"),
        _ => None,
    }
}

fn decode_clause(key: &str) -> Option<Clause> {
    let mut parts = key.split(':');
    Some(Clause { relation: parts.next()?.to_string(), context: parts.next()?.to_string(), outcome: parts.next()?.to_string() })
}

fn speak_clause(entity: &str, clause: &Clause) -> String {
    let core = match clause.relation.as_str() {
        "is" => format!("{entity} is {}", clause.outcome),
        "is not" => format!("{entity} is not {}", clause.outcome),
        _ => format!("{entity} {} {}", clause.relation, clause.outcome),
    };
    if clause.context.is_empty() { core } else { format!("{core} at {}", clause.context) }
}

fn recall(ledger: &Ledger, sentence: &str) -> Option<Structural> {
    if parse(sentence).is_none() {
        return None;
    }
    let mut residual = ActiveResidual::new(0);
    let step = serve(&LibrarianBrain, sentence, ledger, &mut residual);
    let decision = match step.decision {
        Decision::Recognized => "recognized",
        Decision::Reconstructed => "reconstructed",
        Decision::Qualified => "qualified",
        Decision::Missing => "missing",
        Decision::Refused => "refused",
        Decision::Proposal => "proposal",
        Decision::BudgetRefusal => "budget",
    };
    Some(Structural { decision, surface: step.surface, conflict: step.conflict, weights_loaded: step.weights_loaded })
}

pub fn run(dir: &Path) -> Result<()> {
    let before = watched(dir);
    let authored = seed_ledger();
    save_ledger(&authored, &dir.join(LEDGER_FILE))?;
    let ledger = load_ledger(&dir.join(LEDGER_FILE))?;
    let ledger_reloaded = ledger.records == authored.records;
    let mut wide = ActiveResidual::new(WIDE_BUDGET);
    let mut tight = ActiveResidual::new(TIGHT_BUDGET);
    let librarian = LibrarianBrain;
    let doctor = DoctorBrain;
    let mut recognized_loads = 0u64;
    let mut compositional_total = 0u32;
    let mut compositional_free = 0u32;
    let mut length_total = 0u32;
    let mut length_free = 0u32;
    let mut ood_proposals = 0u32;
    let mut ood_stored = 0u32;
    let mut weights_loaded = 0u64;
    let mut facts_from_proposals = 0u32;

    let specs = canonical();
    let sentences_unique = {
        let set: BTreeSet<&str> = specs.iter().map(|spec| spec.sentence.as_str()).collect();
        set.len() == specs.len()
    };
    let specs_match = specs.len() == CANONICAL_TOTAL
        && specs.len() == pattern_total()
        && sentences_unique
        && specs.iter().all(|spec| parse(&spec.sentence) == Some(spec.skeleton.clone()) && render(&spec.skeleton) == spec.sentence);
    for spec in &specs {
        compositional_total += 1;
        let step = serve(&librarian, &spec.sentence, &ledger, &mut wide);
        if step.weights_loaded {
            recognized_loads += 1;
            weights_loaded += 1;
        }
        if !step.weights_loaded && step.decision != Decision::Proposal && step.decision != Decision::BudgetRefusal {
            compositional_free += 1;
        }
        if spec.sentence.len() > 32 {
            length_total += 1;
            if !step.weights_loaded && step.decision == Decision::Recognized {
                length_free += 1;
            }
        }
    }
    for sentence in out_of_grammar() {
        let step = serve(&librarian, &sentence, &ledger, &mut wide);
        if step.weights_loaded {
            weights_loaded += 1;
        }
        if step.stored {
            ood_stored += 1;
            facts_from_proposals += 1;
        }
        if step.decision == Decision::Proposal {
            ood_proposals += 1;
        }
    }
    let mut budget_requests = 0u32;
    let mut refusals = 0u32;
    for sentence in out_of_grammar() {
        budget_requests += 1;
        let step = serve(&librarian, &sentence, &ledger, &mut tight);
        if step.decision == Decision::BudgetRefusal {
            refusals += 1;
        }
        if step.weights_loaded {
            weights_loaded += 1;
        }
        if step.stored {
            ood_stored += 1;
        }
    }
    let lib_surface = serve(&librarian, "what is oak", &ledger, &mut wide).surface;
    let doc_surface = serve(&doctor, "what is oak", &ledger, &mut wide).surface;
    let dawn = serve(&librarian, "what is oak at dawn", &ledger, &mut wide);
    let frost = serve(&librarian, "what is oak at frost", &ledger, &mut wide);
    let market = serve(&librarian, "what is oak at market", &ledger, &mut wide);
    let qualified = "oak is hot at dawn; oak is cold at frost";
    let lamp = serve(&librarian, "what is lamp at frost", &ledger, &mut wide);
    let river = serve(&librarian, "what is river at storm", &ledger, &mut wide);
    let bell = serve(&librarian, "what is bell at dawn", &ledger, &mut wide);
    let river_doctor = serve(&doctor, "what is river at storm", &ledger, &mut wide);
    let bell_doctor = serve(&doctor, "what is bell at dawn", &ledger, &mut wide);
    let negation_retrieved = lamp.decision == Decision::Reconstructed && lamp.surface == "lamp is not hot at frost" && !lamp.weights_loaded;
    let contradiction_refused = river.decision == Decision::Refused
        && river.surface.is_empty()
        && !river.stored
        && !river.weights_loaded
        && river_doctor.decision == Decision::Refused
        && river_doctor.surface == river.surface
        && retained(&ledger, "river", "storm", "contradicted") == 2;
    let unverified_refused = bell.decision == Decision::Refused
        && bell.surface.is_empty()
        && !bell.stored
        && !bell.weights_loaded
        && bell_doctor.decision == Decision::Refused
        && retained(&ledger, "bell", "dawn", "unverified") == 1;
    let retrieval_by_context = dawn.decision == Decision::Reconstructed
        && dawn.surface == "oak is hot at dawn"
        && frost.decision == Decision::Reconstructed
        && frost.surface == "oak is cold at frost"
        && lib_surface == qualified
        && lib_surface == doc_surface
        && market.decision == Decision::Missing
        && market.surface.is_empty()
        && !market.weights_loaded
        && !market.stored
        && distinct_oak_facts(&ledger)
        && negation_retrieved
        && contradiction_refused
        && unverified_refused
        && ledger_reloaded;
    let compound = ledger_from(&["oak is hot and shut at dawn"]);
    let compound_step = serve(&librarian, "what is oak at dawn", &compound, &mut wide);
    let compatible = ledger_from(&["oak is hot at dawn", "oak is open at dawn"]);
    let compatible_step = serve(&librarian, "what is oak at dawn", &compatible, &mut wide);
    let exclusive = ledger_from(&["oak is hot at dawn", "oak is cold at dawn"]);
    let exclusive_step = serve(&librarian, "what is oak at dawn", &exclusive, &mut wide);
    let attribute_families = compound_step.surface == "oak is hot and shut at dawn"
        && compound.records.iter().all(|fact| fact.standing == "consistent")
        && compatible_step.decision == Decision::Qualified
        && compatible_step.surface == "oak is hot at dawn; oak is open at dawn"
        && compatible.records.iter().all(|fact| fact.standing == "consistent")
        && exclusive_step.decision == Decision::Refused
        && exclusive_step.surface.is_empty()
        && retained(&exclusive, "oak", "dawn", "contradicted") == 2;
    let repeated = ledger_from(&["kettle is shut", "kettle is shut"]);
    let denial = ledger_from(&["oak is hot at dawn", "oak is not hot at dawn"]);
    let denial_step = serve(&librarian, "what is oak at dawn", &denial, &mut wide);
    let mixed = ledger_from(&["oak is open at dawn", "oak is hot at dawn", "oak is cold at dawn"]);
    let mixed_step = serve(&librarian, "what is oak at dawn", &mixed, &mut wide);
    let semantic_consistency = repeated.records.len() == 1
        && repeated.records[0].evidence == vec!["kettle is shut".to_string()]
        && denial.records.len() == 2
        && denial.records.iter().all(|fact| fact.standing == "contradicted")
        && denial_step.decision == Decision::Refused
        && denial_step.surface.is_empty()
        && denial_step.conflict == "hot denied"
        && mixed_step.surface == "oak is open at dawn"
        && mixed_step.conflict == "temperature cold/hot"
        && !mixed_step.weights_loaded;
    let separate_denials = ledger_from(&["oak is hot at dawn", "oak is not hot at dawn", "oak is cold at frost", "oak is not cold at frost"]);
    let separate_step = serve(&librarian, "what is oak", &separate_denials, &mut wide);
    let recovered = ledger_from(&["oak is hot and open at dawn", "oak is cold at dawn"]);
    let recovered_step = serve(&librarian, "what is oak at dawn", &recovered, &mut wide);
    let contexts_stay_separate = separate_step.decision == Decision::Refused
        && separate_step.surface.is_empty()
        && separate_step.conflict == "Dawn: hot denied. Frost: cold denied."
        && recovered_step.surface == "oak is open at dawn"
        && recovered_step.conflict == "temperature cold/hot"
        && !recovered_step.surface.contains("hot")
        && recovered.records.iter().any(|fact| fact.outcome == "open" && fact.standing == "consistent")
        && recovered.records.iter().filter(|fact| fact.outcome == "hot" || fact.outcome == "cold").all(|fact| fact.standing == "contradicted");
    let cross = retrieval_by_context;
    let promotion = Promotion {
        compositional_better: false,
        active_within_baseline: wide.peak() <= LEADING_PARAMETERS,
        no_regression: false,
        residual_ok: !wide.went_negative() && !tight.went_negative(),
        refusal_preserved: refusals == budget_requests && budget_requests > 0,
    };
    let after = watched(dir);
    let touched = before != after;
    let protocol_ok = !touched
        && recognized_loads == 0
        && weights_loaded == 0
        && ood_stored == 0
        && compositional_total == CANONICAL_TOTAL as u32
        && specs_match
        && compositional_free == compositional_total
        && length_total > 0
        && length_free == length_total
        && ood_proposals > 0
        && retrieval_by_context
        && attribute_families
        && semantic_consistency
        && contexts_stay_separate
        && !promotion.promoted()
        && promotion.residual_ok
        && promotion.refusal_preserved
        && wide.peak() == LEADING_PARAMETERS
        && tight.active() == 0
        && wide.active() == 0
        && librarian.required_specialists() == vec!["language"]
        && doctor.required_specialists() == vec!["language"]
        && skeleton_has_no_surface();
    let report = Report {
        protocol_ok,
        leading_reader: LEADING_READER,
        promoted: promotion.promoted(),
        recognized_weight_loads: recognized_loads,
        compositional_weight_free: compositional_free,
        compositional_total,
        length_over_32_weight_free: length_free,
        length_over_32_total: length_total,
        cross_brain_same_skeleton: cross,
        retrieval_by_context,
        negation_retrieved,
        contradiction_refused,
        unverified_refused,
        ledger_reloaded,
        attribute_families,
        semantic_consistency,
        ood_proposals,
        ood_stored,
        refusals_under_budget: refusals,
        budget_requests,
        peak_active_parameters: wide.peak(),
        parameter_peak_is: "reservation",
        reader_loaded: false,
        wide_budget: WIDE_BUDGET,
        tight_budget: TIGHT_BUDGET,
        residual_negative: wide.went_negative() || tight.went_negative(),
        locked_reader_touched: touched,
        weights_loaded,
        facts_stored_from_proposals: facts_from_proposals,
    };
    std::fs::write(dir.join(REPORT), serde_json::to_string_pretty(&report)?)?;
    println!("=== FOUNDATION v0.10.8 ===");
    println!("Leading reader {LEADING_READER}. Parameters {LEADING_PARAMETERS}. This harness does not load it and does not replace it.");
    println!(
        "Canonical sentences {compositional_free}/{compositional_total} weight-free. The expected skeleton is not built by the parser. Length over 32 bytes {length_free}/{length_total}."
    );
    println!(
        "Out of grammar proposals {ood_proposals} stored {ood_stored}. Peak {LEADING_PARAMETERS} is a reservation, not a loaded model. Reader loaded: false."
    );
    println!(
        "Wide budget {WIDE_BUDGET} permits that reservation. Tight budget {TIGHT_BUDGET} refuses it. Refusals {refusals}/{budget_requests}. Residual negative: {}.",
        report.residual_negative
    );
    println!("Reconstructed surface keeps context: {lib_surface}. Cross-brain: {cross}.");
    println!("  what is oak at dawn -> {}", dawn.surface);
    println!("  what is oak at frost -> {}", frost.surface);
    println!("  what is oak -> {lib_surface}");
    println!("  what is oak at market -> missing");
    println!("  what is lamp at frost -> {}", lamp.surface);
    println!("  what is river at storm -> refused contradicted, retained {}", retained(&ledger, "river", "storm", "contradicted"));
    println!("  what is bell at dawn -> refused unverified, retained {}", retained(&ledger, "bell", "dawn", "unverified"));
    println!("  hot and open at dawn -> {}", compatible_step.surface);
    println!("  hot and shut at dawn -> {}", compound_step.surface);
    println!("  hot and cold at dawn -> refused contradicted, retained {}", retained(&exclusive, "oak", "dawn", "contradicted"));
    println!("  hot and not hot at dawn -> refused, conflict {}", denial_step.conflict);
    println!("  open with hot and cold at dawn -> {}, conflict {}", mixed_step.surface, mixed_step.conflict);
    println!("Repeated evidence stays one record: {}.", repeated.records[0].evidence.len() == 1);
    println!("  independent denials -> {}", separate_step.conflict);
    println!("  open recovered from hot and open -> {}, conflict {}", recovered_step.surface, recovered_step.conflict);
    println!("Ledger reloaded: {ledger_reloaded}. Neither brain returned a contradicted or unverified fact.");
    println!("Promoted: {}. A grammar score is not a better reader.", promotion.promoted());
    if protocol_ok {
        println!("PASS: the foundation protocol held. A score is not a promotion.");
        println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
        Ok(())
    } else {
        println!("FAIL: the foundation protocol did not hold.");
        anyhow::bail!("foundation protocol")
    }
}

impl Promotion {
    fn promoted(&self) -> bool {
        self.compositional_better && self.active_within_baseline && self.no_regression && self.residual_ok && self.refusal_preserved
    }
}

fn serve(brain: &impl BrainFramework, sentence: &str, ledger: &Ledger, residual: &mut ActiveResidual) -> Step {
    let parsed = parse(sentence);
    if let Some(skeleton) = parsed {
        if skeleton.relation == "query" {
            let found = lookup(ledger, &skeleton.entity, &skeleton.context);
            let conflict = conflict_note(ledger, &skeleton.entity, &skeleton.context);
            let _ = brain.name();
            if !found.is_empty() {
                let surfaces: Vec<String> = found.iter().map(|fact| render_record(fact)).collect();
                return if surfaces.len() == 1 {
                    Step { decision: Decision::Reconstructed, weights_loaded: false, stored: false, surface: surfaces[0].clone(), conflict }
                } else {
                    Step { decision: Decision::Qualified, weights_loaded: false, stored: false, surface: surfaces.join("; "), conflict }
                };
            }
            let blocked = placed(ledger, &skeleton.entity, &skeleton.context).iter().any(|fact| {
                (fact.relation == "is" || fact.relation == "is not") && fact.standing != "consistent"
            });
            return if blocked {
                Step { decision: Decision::Refused, weights_loaded: false, stored: false, surface: String::new(), conflict }
            } else {
                Step { decision: Decision::Missing, weights_loaded: false, stored: false, surface: String::new(), conflict: String::new() }
            };
        }
        let _ = brain.name();
        return Step {
            decision: Decision::Recognized,
            weights_loaded: false,
            stored: false,
            surface: render(&skeleton),
            conflict: String::new(),
        };
    }
    if !brain.required_specialists().contains(&"language") {
        return Step {
            decision: Decision::BudgetRefusal,
            weights_loaded: false,
            stored: false,
            surface: String::new(),
            conflict: String::new(),
        };
    }
    if !residual.charge(LEADING_PARAMETERS) {
        return Step {
            decision: Decision::BudgetRefusal,
            weights_loaded: false,
            stored: false,
            surface: String::new(),
            conflict: String::new(),
        };
    }
    residual.release(LEADING_PARAMETERS);
    Step {
        decision: Decision::Proposal,
        weights_loaded: false,
        stored: false,
        surface: String::new(),
        conflict: String::new(),
    }
}

fn seed_ledger() -> Ledger {
    let mut ledger = ledger_from(&[
        "oak is hot at dawn",
        "oak is cold at frost",
        "kettle is shut",
        "lamp is not hot at frost",
        "river is hot at storm",
        "river is cold at storm",
    ]);
    ledger.push(Record {
        entity: "bell".into(),
        context: "dawn".into(),
        relation: "is".into(),
        outcome: "hot".into(),
        standing: "unverified".into(),
        evidence: Vec::new(),
        sources: Vec::new(),
        retractions: Vec::new(),
        seals: Vec::new(),
    });
    ledger
}

fn ledger_from(sentences: &[&str]) -> Ledger {
    let mut grouped: BTreeMap<String, Vec<(String, Skeleton)>> = BTreeMap::new();
    for sentence in sentences {
        let Some(fact) = parse(sentence) else { continue };
        if fact.relation == "query" {
            continue;
        }
        grouped.entry(slot(&fact)).or_default().push(((*sentence).to_string(), fact));
    }
    let mut records: Vec<Record> = Vec::new();
    for group in grouped.into_values() {
        let facts: Vec<Skeleton> = group.iter().map(|(_, fact)| fact.clone()).collect();
        for (sentence, fact) in group {
            if let Some(existing) = records.iter_mut().find(|record| {
                record.entity == fact.entity && record.context == fact.context && record.relation == fact.relation && record.outcome == fact.outcome
            }) {
                if !existing.evidence.contains(&sentence) {
                    existing.evidence.push(sentence);
                }
                continue;
            }
            let standing = record_standing(&fact, &facts);
            records.push(Record {
                entity: fact.entity,
                context: fact.context,
                relation: fact.relation,
                outcome: fact.outcome,
                standing,
                evidence: vec![sentence],
                sources: Vec::new(),
                retractions: Vec::new(),
                seals: Vec::new(),
            });
        }
    }
    Ledger::from_records(recover_parts(records))
}

fn slot(fact: &Skeleton) -> String {
    let family = if fact.relation == "is" || fact.relation == "is not" { "is" } else { fact.relation.as_str() };
    format!("{}|{}|{family}", fact.entity, fact.context)
}

fn record_standing(fact: &Skeleton, group: &[Skeleton]) -> String {
    let (asserted, denied, families) = claims(group);
    let parts: Vec<&str> = if fact.relation == "is" || fact.relation == "is not" { fact.outcome.split('+').collect() } else { vec![fact.outcome.as_str()] };
    if fact.relation == "is not" {
        return if parts.iter().any(|part| asserted.contains(*part)) { "contradicted".to_string() } else { "consistent".to_string() };
    }
    let denied_part = parts.iter().any(|part| denied.contains(*part));
    let family_conflict = parts.iter().any(|part| families.get(attribute_family(part).unwrap_or("")).is_some_and(|values| values.len() > 1));
    if denied_part || family_conflict { "contradicted".to_string() } else { "consistent".to_string() }
}

fn claims(facts: &[Skeleton]) -> (BTreeSet<String>, BTreeSet<String>, BTreeMap<String, BTreeSet<String>>) {
    let mut asserted = BTreeSet::new();
    let mut denied = BTreeSet::new();
    let mut families: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for fact in facts {
        let negative = fact.relation == "is not";
        let parts: Vec<&str> = if fact.relation == "is" || negative { fact.outcome.split('+').collect() } else { vec![fact.outcome.as_str()] };
        for part in parts {
            if negative {
                denied.insert(part.to_string());
            } else {
                asserted.insert(part.to_string());
                if let Some(family) = attribute_family(part) {
                    families.entry(family.to_string()).or_default().insert(part.to_string());
                }
            }
        }
    }
    (asserted, denied, families)
}

fn attribute_family(value: &str) -> Option<&'static str> {
    match value {
        "hot" | "cold" => Some("temperature"),
        "open" | "shut" => Some("openness"),
        "full" | "empty" => Some("fill"),
        "loud" | "quiet" => Some("sound"),
        "blue" | "green" | "white" | "black" | "yellow" | "gray" | "orange" | "dark" => Some("color"),
        _ => None,
    }
}

fn save_ledger(ledger: &Ledger, path: &Path) -> Result<()> {
    let partial = path.with_extension("json.partial");
    let backup = path.with_extension("json.bak");
    let generation = generation_of(path).max(generation_of(&backup)).saturating_add(1);
    let body = format!("{generation}\n{}", serde_json::to_string_pretty(&ledger.records)?);
    write_synced(&partial, body.as_bytes())?;
    write_synced(&backup, body.as_bytes())?;
    if path.is_file() {
        std::fs::remove_file(path)?;
    }
    if let Err(error) = std::fs::rename(&partial, path) {
        if backup.is_file() && !path.is_file() {
            let _ = std::fs::copy(&backup, path);
        }
        return Err(error.into());
    }
    Ok(())
}

fn write_synced(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = std::fs::File::create(path)?;
    use std::io::Write;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

fn generation_of(path: &Path) -> u64 {
    readable_records(path).map(|(generation, _)| generation).unwrap_or(0)
}

fn readable_records(path: &Path) -> Option<(u64, Vec<Record>)> {
    let text = std::fs::read_to_string(path).ok()?;
    let trimmed = text.trim();
    if let Some((generation, body)) = trimmed.split_once('\n') {
        if let Ok(generation) = generation.parse::<u64>() {
            if let Ok(records) = serde_json::from_str::<Vec<Record>>(body) {
                return Some((generation, records));
            }
        }
    }
    serde_json::from_str::<Vec<Record>>(trimmed).ok().map(|records| (0, records))
}

fn load_ledger(path: &Path) -> Result<Ledger> {
    let mut best: Option<(u64, Vec<Record>)> = None;
    for candidate in [path, &path.with_extension("json.bak"), &path.with_extension("json.partial")] {
        let Some((generation, records)) = readable_records(candidate) else {
            continue;
        };
        if best.as_ref().is_none_or(|(kept, _)| generation > *kept) {
            best = Some((generation, records));
        }
    }
    let Some((_, records)) = best else {
        anyhow::bail!("ledger unreadable and no complete copy");
    };
    Ok(Ledger::from_records(recompute(records)))
}

fn recompute(mut records: Vec<Record>) -> Vec<Record> {
    for record in &mut records {
        let mut seen = BTreeSet::new();
        record.evidence.retain(|sentence| seen.insert(sentence.clone()));
    }
    let mut claims_by_slot: BTreeMap<String, Vec<Skeleton>> = BTreeMap::new();
    let mut evidence_by_slot: BTreeMap<String, Vec<(String, Skeleton)>> = BTreeMap::new();
    for record in &records {
        let owner = record_slot(record);
        for sentence in &record.evidence {
            if let Some(fact) = parse(sentence) {
                evidence_by_slot.entry(owner.clone()).or_default().push((sentence.clone(), fact.clone()));
                if fact.relation != "query" {
                    claims_by_slot.entry(slot(&fact)).or_default().push(fact);
                }
            }
        }
    }
    let supports_by_record: Vec<usize> = records
        .iter()
        .map(|record| evidence_by_slot.get(&record_slot(record)).map(|evidence| support_from(evidence, record)).unwrap_or(0))
        .collect();
    for (record, supports) in records.iter_mut().zip(supports_by_record) {
        if supports == 0 {
            if record.standing != "contradicted" {
                record.standing = witness_standing(record);
            }
            continue;
        }
        let kept_unverified = record.standing == "unverified";
        let sources = source_count(record);
        let key = slot(&Skeleton {
            entity: record.entity.clone(),
            context: record.context.clone(),
            relation: record.relation.clone(),
            outcome: record.outcome.clone(),
        });
        let group = claims_by_slot.get(&key).cloned().unwrap_or_default();
        let computed = record_standing(
            &Skeleton { entity: record.entity.clone(), context: record.context.clone(), relation: record.relation.clone(), outcome: record.outcome.clone() },
            &group,
        );
        record.standing = standing_after(kept_unverified, sources, &computed);
    }
    adjudicate(&mut records);
    recover_parts(records)
}

fn evidence_supports(fact: &Skeleton, record: &Record) -> bool {
    fact.entity == record.entity
        && fact.context == record.context
        && fact.relation == record.relation
        && (fact.outcome == record.outcome || fact.outcome.split('+').any(|part| part == record.outcome))
}

fn recover_parts(records: Vec<Record>) -> Vec<Record> {
    let mut produced = Vec::new();
    for record in &records {
        if record.relation != "is" || !record.outcome.contains('+') {
            merge_record(&mut produced, record.clone());
            continue;
        }
        if !evidence_supports_record(record) {
            let mut kept = record.clone();
            kept.standing = "unverified".to_string();
            merge_record(&mut produced, kept);
            continue;
        }
        let group = slot_skeletons(&records, record);
        let parts: Vec<&str> = record.outcome.split('+').collect();
        let standings: Vec<String> = parts.iter().map(|part| part_standing(part, record, &group)).collect();
        let uniform = standings.iter().all(|standing| standing == "consistent") || standings.iter().all(|standing| standing == "contradicted");
        if uniform {
            let mut kept = record.clone();
            if standings[0] == "contradicted" {
                kept.standing = "contradicted".to_string();
            } else if record.standing == "unverified" {
                kept.standing = "unverified".to_string();
            } else {
                kept.standing = standings[0].clone();
            }
            merge_record(&mut produced, kept);
            continue;
        }
        for (part, standing) in parts.into_iter().zip(standings) {
            let standing = if standing == "contradicted" {
                "contradicted".to_string()
            } else if record.standing == "unverified" {
                "unverified".to_string()
            } else {
                standing
            };
            merge_record(&mut produced, Record {
                entity: record.entity.clone(),
                context: record.context.clone(),
                relation: record.relation.clone(),
                outcome: part.to_string(),
                standing,
                evidence: record.evidence.clone(),
                sources: record.sources.clone(),
                retractions: record.retractions.clone(),
                seals: record.seals.clone(),
            });
        }
    }
    produced
}

fn part_standing(part: &str, record: &Record, group: &[Skeleton]) -> String {
    record_standing(
        &Skeleton { entity: record.entity.clone(), context: record.context.clone(), relation: record.relation.clone(), outcome: part.to_string() },
        group,
    )
}

fn evidence_supports_record(record: &Record) -> bool {
    record.evidence.iter().any(|sentence| parse(sentence).is_some_and(|fact| evidence_supports(&fact, record)))
}

fn slot_skeletons(records: &[Record], record: &Record) -> Vec<Skeleton> {
    let key = slot(&Skeleton { entity: record.entity.clone(), context: record.context.clone(), relation: record.relation.clone(), outcome: record.outcome.clone() });
    records
        .iter()
        .filter(|other| {
            evidence_supports_record(other)
                && slot(&Skeleton { entity: other.entity.clone(), context: other.context.clone(), relation: other.relation.clone(), outcome: other.outcome.clone() }) == key
        })
        .map(|other| Skeleton { entity: other.entity.clone(), context: other.context.clone(), relation: other.relation.clone(), outcome: other.outcome.clone() })
        .collect()
}

fn merge_record(records: &mut Vec<Record>, record: Record) {
    if let Some(existing) = records.iter_mut().find(|found| {
        found.entity == record.entity && found.context == record.context && found.relation == record.relation && found.outcome == record.outcome
    }) {
        for sentence in record.evidence {
            if !existing.evidence.contains(&sentence) {
                existing.evidence.push(sentence);
            }
        }
        for source in record.sources {
            if !existing.sources.contains(&source) {
                existing.sources.push(source);
            }
        }
        for source in &record.retractions {
            if !existing.retractions.contains(source) {
                existing.retractions.push(source.clone());
            }
        }
        for seal in &record.seals {
            if !existing.seals.contains(seal) {
                existing.seals.push(seal.clone());
            }
        }
        if record.standing == "contradicted" || existing.standing == "contradicted" {
            existing.standing = "contradicted".into();
        } else if record.standing == "unverified" || existing.standing == "unverified" {
            existing.standing = "unverified".into();
        }
        return;
    }
    records.push(record);
}

fn conflict_note(ledger: &Ledger, entity: &str, context: &str) -> String {
    let mut by_context: BTreeMap<String, Vec<Skeleton>> = BTreeMap::new();
    for fact in placed(ledger, entity, context) {
        if fact.standing == "contradicted" && (fact.relation == "is" || fact.relation == "is not") {
            by_context.entry(fact.context.clone()).or_default().push(Skeleton {
                entity: fact.entity.clone(),
                context: fact.context.clone(),
                relation: fact.relation.clone(),
                outcome: fact.outcome.clone(),
            });
        }
    }
    let mut lines = Vec::new();
    for (place, facts) in by_context {
        let note = note_for(&facts);
        if note.is_empty() {
            continue;
        }
        if context.is_empty() {
            lines.push(format!("{}: {note}.", context_label(&place)));
        } else {
            lines.push(note);
        }
    }
    if context.is_empty() { lines.join(" ") } else { lines.join("; ") }
}

fn note_for(facts: &[Skeleton]) -> String {
    let (asserted, denied, families) = claims(facts);
    let mut notes = Vec::new();
    for (family, values) in &families {
        if values.len() > 1 {
            notes.push(format!("{family} {}", values.iter().cloned().collect::<Vec<_>>().join("/")));
        }
    }
    for item in asserted.intersection(&denied) {
        notes.push(format!("{item} denied"));
    }
    notes.join("; ")
}

fn context_label(context: &str) -> String {
    let mut letters = context.chars();
    match letters.next() {
        Some(first) => first.to_uppercase().collect::<String>() + letters.as_str(),
        None => "No context".to_string(),
    }
}

fn lookup<'a>(ledger: &'a Ledger, entity: &str, context: &str) -> Vec<&'a Record> {
    let mut found: Vec<&Record> = if context.is_empty() {
        ledger.by_entity.get(entity).map(|indexes| indexes.iter().map(|index| &ledger.records[*index]).collect()).unwrap_or_default()
    } else {
        ledger.by_place.get(&format!("{entity}|{context}")).map(|indexes| indexes.iter().map(|index| &ledger.records[*index]).collect()).unwrap_or_default()
    };
    found.retain(|fact| fact.standing == "consistent" && (fact.relation == "is" || fact.relation == "is not"));
    found.sort_by(|left, right| (&left.context, &left.relation, &left.outcome).cmp(&(&right.context, &right.relation, &right.outcome)));
    found
}

fn placed<'a>(ledger: &'a Ledger, entity: &str, context: &str) -> Vec<&'a Record> {
    if context.is_empty() {
        ledger.by_entity.get(entity).map(|indexes| indexes.iter().map(|index| &ledger.records[*index]).collect()).unwrap_or_default()
    } else {
        ledger.by_place.get(&format!("{entity}|{context}")).map(|indexes| indexes.iter().map(|index| &ledger.records[*index]).collect()).unwrap_or_default()
    }
}

fn retained(ledger: &Ledger, entity: &str, context: &str, standing: &str) -> usize {
    placed(ledger, entity, context).iter().filter(|fact| fact.standing == standing).count()
}

fn compose_query(ledger: &Ledger, sentence: &str) -> Option<Structural> {
    let words: Vec<&str> = sentence.split_whitespace().collect();
    let (attribute, entity, relation, context) = match words.as_slice() {
        ["what", attribute, "does", entity, relation, "at", context]
            if ATTRS.contains(attribute) && named_entity(entity) && known_relation(relation) && CONTEXTS.contains(context) =>
        {
            (*attribute, *entity, *relation, *context)
        }
        _ => return None,
    };
    let Some(indexes) = ledger.by_place.get(&format!("{entity}|{context}")) else {
        return Some(missing());
    };
    let mut said = Vec::new();
    let mut contradicted = false;
    for index in indexes {
        let record = &ledger.records[*index];
        if record.relation != relation || record.standing != "consistent" || !named_entity(&record.outcome) {
            continue;
        }
        let key = format!("{}|{context}|is|{attribute}", record.outcome);
        if let Some(found) = ledger.by_identity.get(&key) {
            if ledger.records[*found].standing == "consistent" {
                said.push(record.outcome.clone());
            } else {
                contradicted = true;
            }
        }
    }
    said.sort();
    said.dedup();
    if said.is_empty() {
        return Some(if contradicted { refused() } else { missing() });
    }
    let decision = if said.len() == 1 { "reconstructed" } else { "qualified" };
    Some(Structural { decision, surface: said.join("; "), conflict: String::new(), weights_loaded: false })
}

fn missing() -> Structural {
    Structural { decision: "missing", surface: String::new(), conflict: String::new(), weights_loaded: false }
}

fn refused() -> Structural {
    Structural { decision: "refused", surface: String::new(), conflict: String::new(), weights_loaded: false }
}

fn blocked_refusal() -> Structural {
    Structural { decision: "refused", surface: String::new(), conflict: "blocked".into(), weights_loaded: false }
}

fn steps_query(ledger: &Ledger, sentence: &str) -> Option<Structural> {
    let words: Vec<&str> = sentence.split_whitespace().collect();
    let (attribute, count, entity, context) = match words.as_slice() {
        ["steps", count, "from", entity, "at", context] if named_entity(entity) && CONTEXTS.contains(context) => (None, *count, *entity, *context),
        ["steps", attribute, count, "from", entity, "at", context] if ATTRS.contains(attribute) && named_entity(entity) && CONTEXTS.contains(context) => (Some(*attribute), *count, *entity, *context),
        _ => return None,
    };
    let Ok(count) = count.parse::<usize>() else { return None };
    if !(1..=6).contains(&count) {
        return None;
    }
    let (reached, blocked) = match walk(ledger, entity, context, count) {
        Walk::Missing => return Some(missing()),
        Walk::Refused => return Some(blocked_refusal()),
        Walk::Reached { entities, blocked } => (entities, blocked),
    };
    let note = if blocked { "blocked".to_string() } else { String::new() };
    let Some(attribute) = attribute else {
        let decision = if reached.len() == 1 { "reconstructed" } else { "qualified" };
        return Some(Structural { decision, surface: reached.join("; "), conflict: note, weights_loaded: false });
    };
    let mut said = Vec::new();
    let mut contradicted = false;
    for entity in reached {
        match attribute_standing(ledger, &entity, context, attribute) {
            Some("consistent") => said.push(entity),
            Some(_) => contradicted = true,
            None => {}
        }
    }
    if said.is_empty() {
        let decision = if contradicted { "refused" } else { "missing" };
        let conflict = if blocked { note } else { String::new() };
        return Some(Structural { decision, surface: String::new(), conflict, weights_loaded: false });
    }
    let decision = if said.len() == 1 { "reconstructed" } else { "qualified" };
    Some(Structural { decision, surface: said.join("; "), conflict: note, weights_loaded: false })
}

enum Walk {
    Reached { entities: Vec<String>, blocked: bool },
    Refused,
    Missing,
}

enum Link {
    Open(String),
    Closed,
}

fn walk(ledger: &Ledger, entity: &str, context: &str, count: usize) -> Walk {
    let mut frontier = vec![entity.to_string()];
    let mut blocked = false;
    for _ in 0..count {
        let mut next = Vec::new();
        let mut closed = false;
        for entity in &frontier {
            for link in links(ledger, entity, context) {
                match link {
                    Link::Open(name) => next.push(name),
                    Link::Closed => closed = true,
                }
            }
        }
        if next.is_empty() {
            return if closed { Walk::Refused } else { Walk::Missing };
        }
        if closed {
            blocked = true;
        }
        next.sort();
        next.dedup();
        frontier = next;
    }
    Walk::Reached { entities: frontier, blocked }
}

fn links(ledger: &Ledger, entity: &str, context: &str) -> Vec<Link> {
    let Some(indexes) = ledger.by_place.get(&format!("{entity}|{context}")) else { return Vec::new() };
    let mut found = Vec::new();
    for index in indexes {
        let record = &ledger.records[*index];
        if record.context != context || !RELS.contains(&record.relation.as_str()) || !named_entity(&record.outcome) {
            continue;
        }
        if record.standing == "consistent" {
            found.push(Link::Open(record.outcome.clone()));
        } else {
            found.push(Link::Closed);
        }
    }
    found
}

fn attribute_standing<'a>(ledger: &'a Ledger, entity: &str, context: &str, attribute: &str) -> Option<&'a str> {
    let key = format!("{entity}|{context}|is|{attribute}");
    ledger.by_identity.get(&key).map(|index| ledger.records[*index].standing.as_str())
}

fn distinct_oak_facts(ledger: &Ledger) -> bool {
    let oaks: Vec<&Record> = ledger.records.iter().filter(|fact| fact.entity == "oak").collect();
    oaks.len() == 2 && oaks.iter().all(|fact| fact.standing == "consistent") && identity_record(oaks[0]) != identity_record(oaks[1])
}

fn identity_record(fact: &Record) -> String {
    format!("{}|{}|{}|{}", fact.entity, fact.context, fact.relation, fact.outcome)
}

fn render_record(fact: &Record) -> String {
    render(&Skeleton { entity: fact.entity.clone(), context: fact.context.clone(), relation: fact.relation.clone(), outcome: fact.outcome.clone() })
}

fn render(skeleton: &Skeleton) -> String {
    let core = if skeleton.relation == "query" {
        format!("what is {}", skeleton.entity)
    } else if skeleton.relation == "is" && skeleton.outcome.contains('+') {
        let (left, right) = skeleton.outcome.split_once('+').unwrap_or(("", ""));
        format!("{} is {left} and {right}", skeleton.entity)
    } else if skeleton.relation == "is" {
        format!("{} is {}", skeleton.entity, skeleton.outcome)
    } else if skeleton.relation == "is not" {
        format!("{} is not {}", skeleton.entity, skeleton.outcome)
    } else if let Some((first, second)) = skeleton.relation.split_once('+') {
        let (mid, last) = skeleton.outcome.split_once('/').unwrap_or(("", ""));
        format!("{} {first} {mid} {second} {last}", skeleton.entity)
    } else {
        format!("{} {} {}", skeleton.entity, skeleton.relation, skeleton.outcome)
    };
    if skeleton.context.is_empty() { core } else { format!("{core} at {}", skeleton.context) }
}

pub(crate) fn structurally_parsed(sentence: &str) -> bool {
    parse(sentence).is_some()
}

fn parse(sentence: &str) -> Option<Skeleton> {
    let words: Vec<&str> = sentence.split_whitespace().collect();
    let entity = |word: &str| named_entity(word);
    let attr = |word: &str| ATTRS.contains(&word);
    let rel = |word: &str| RELS.contains(&word);
    let ctx = |word: &str| CONTEXTS.contains(&word);
    match words.as_slice() {
        ["what", "is", e, "at", c] if entity(e) && ctx(c) => Some(skeleton(e, c, "query", "")),
        ["what", "is", e] if entity(e) => Some(skeleton(e, "", "query", "")),
        ["at", c, e, "is", a] if ctx(c) && entity(e) && attr(a) => Some(skeleton(e, c, "is", a)),
        [e, "is", "not", a, "at", c] if entity(e) && attr(a) && ctx(c) => Some(skeleton(e, c, "is not", a)),
        [e, "is", "not", a] if entity(e) && attr(a) => Some(skeleton(e, "", "is not", a)),
        [e, "is", a, "and", b, "at", c] if entity(e) && attr(a) && attr(b) && a != b && ctx(c) => Some(skeleton(e, c, "is", &format!("{a}+{b}"))),
        [e, "is", a, "and", b] if entity(e) && attr(a) && attr(b) && a != b => Some(skeleton(e, "", "is", &format!("{a}+{b}"))),
        [e, "is", a, "at", c] if entity(e) && attr(a) && ctx(c) => Some(skeleton(e, c, "is", a)),
        [e, "is", a] if entity(e) && attr(a) => Some(skeleton(e, "", "is", a)),
        [e, r1, mid, r2, last, "at", c] if entity(e) && rel(r1) && entity(mid) && rel(r2) && entity(last) && ctx(c) && e != mid && mid != last => {
            Some(skeleton(e, c, &format!("{r1}+{r2}"), &format!("{mid}/{last}")))
        }
        [e, r, other, "at", c] if entity(e) && rel(r) && entity(other) && ctx(c) && e != other => Some(skeleton(e, c, r, other)),
        [e, r, other] if entity(e) && rel(r) && entity(other) && e != other => Some(skeleton(e, "", r, other)),
        _ => None,
    }
}

fn named_entity(word: &str) -> bool {
    ENTITIES.contains(&word) || structural_id(word)
}

fn structural_id(word: &str) -> bool {
    let Some(rest) = word.strip_prefix('n') else { return false };
    rest.len() == 4 && rest.bytes().all(|byte| byte.is_ascii_digit())
}

fn skeleton(entity: &str, context: &str, relation: &str, outcome: &str) -> Skeleton {
    Skeleton { entity: entity.into(), context: context.into(), relation: relation.into(), outcome: outcome.into() }
}

struct Spec {
    sentence: String,
    skeleton: Skeleton,
}

fn canonical() -> Vec<Spec> {
    let mut specs = Vec::with_capacity(CANONICAL_TOTAL);
    for entity in ENTITIES {
        specs.push(Spec { sentence: format!("what is {entity}"), skeleton: skeleton(entity, "", "query", "") });
        for ctx in CONTEXTS {
            specs.push(Spec { sentence: format!("what is {entity} at {ctx}"), skeleton: skeleton(entity, ctx, "query", "") });
        }
        for attr in ATTRS {
            specs.push(Spec { sentence: format!("{entity} is {attr}"), skeleton: skeleton(entity, "", "is", attr) });
            specs.push(Spec { sentence: format!("{entity} is not {attr}"), skeleton: skeleton(entity, "", "is not", attr) });
            for ctx in CONTEXTS {
                specs.push(Spec { sentence: format!("{entity} is {attr} at {ctx}"), skeleton: skeleton(entity, ctx, "is", attr) });
                specs.push(Spec { sentence: format!("{entity} is not {attr} at {ctx}"), skeleton: skeleton(entity, ctx, "is not", attr) });
            }
        }
        for left in ATTRS {
            for right in ATTRS {
                if left == right {
                    continue;
                }
                specs.push(Spec {
                    sentence: format!("{entity} is {left} and {right}"),
                    skeleton: skeleton(entity, "", "is", &format!("{left}+{right}")),
                });
                for ctx in CONTEXTS {
                    specs.push(Spec {
                        sentence: format!("{entity} is {left} and {right} at {ctx}"),
                        skeleton: skeleton(entity, ctx, "is", &format!("{left}+{right}")),
                    });
                }
            }
        }
        for other in ENTITIES {
            if other == entity {
                continue;
            }
            for rel in RELS {
                specs.push(Spec { sentence: format!("{entity} {rel} {other}"), skeleton: skeleton(entity, "", rel, other) });
                for ctx in CONTEXTS {
                    specs.push(Spec { sentence: format!("{entity} {rel} {other} at {ctx}"), skeleton: skeleton(entity, ctx, rel, other) });
                }
            }
            for last in ENTITIES {
                if last == other {
                    continue;
                }
                for first in RELS {
                    for second in RELS {
                        for ctx in CONTEXTS {
                            specs.push(Spec {
                                sentence: format!("{entity} {first} {other} {second} {last} at {ctx}"),
                                skeleton: skeleton(entity, ctx, &format!("{first}+{second}"), &format!("{other}/{last}")),
                            });
                        }
                    }
                }
            }
        }
    }
    specs
}

fn pattern_total() -> usize {
    let entities = ENTITIES.len();
    let attrs = ATTRS.len();
    let rels = RELS.len();
    let contexts = CONTEXTS.len();
    let queries = entities;
    let situated = entities * contexts;
    let positive = entities * attrs;
    let positive_at = positive * contexts;
    let negated = entities * attrs;
    let negated_at = negated * contexts;
    let compound = entities * attrs * (attrs - 1);
    let compound_at = compound * contexts;
    let simple = entities * (entities - 1) * rels;
    let contextual = simple * contexts;
    let chained = entities * rels * (entities - 1) * rels * (entities - 1) * contexts;
    queries + situated + positive + positive_at + negated + negated_at + compound + compound_at + simple + contextual + chained
}

fn out_of_grammar() -> Vec<String> {
    vec![
        "dragon is hot".into(),
        "please describe oak".into(),
        "oak seems hot".into(),
        "the market is loud today".into(),
    ]
}

fn skeleton_has_no_surface() -> bool {
    let ledger = seed_ledger();
    let oak = ledger.records.iter().find(|fact| fact.entity == "oak" && fact.context == "dawn").unwrap();
    let rendered = render_record(oak);
    let stored = serde_json::to_string(oak).unwrap_or_default();
    rendered == "oak is hot at dawn" && oak.standing == "consistent" && !stored.contains("\"sentence\"") && stored.contains("\"outcome\":\"hot\"")
}

fn watched(dir: &Path) -> Vec<Option<Vec<u8>>> {
    WATCHED.iter().map(|name| std::fs::read(dir.join(name)).ok()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_recognized_query_rebuilds_the_surface_and_loads_no_weights() {
        let ledger = seed_ledger();
        let mut residual = ActiveResidual::new(200_000);
        let step = serve(&LibrarianBrain, "what is kettle", &ledger, &mut residual);
        assert_eq!(step.decision, Decision::Reconstructed);
        assert_eq!(step.surface, "kettle is shut");
        assert!(!step.weights_loaded);
        assert!(!step.stored);
        assert_eq!(residual.active(), 0);
        assert!(skeleton_has_no_surface());
        let novel = serve(&LibrarianBrain, "what is oak at market", &ledger, &mut residual);
        assert_eq!(novel.decision, Decision::Missing);
        assert!(!novel.weights_loaded);
    }

    #[test]
    fn ask_returns_a_licensed_sentence_without_storing_it() {
        let mut session = Session::blank();
        assert!(session.note_external(b"n1010 is hot at dawn\n").is_some());
        assert!(session.note_external(b"n1010 is hot at dawn\nwitness\n").is_some());
        assert!(session.note_external(b"n1010 is shut at frost\n").is_some());
        assert!(session.note_external(b"n1010 is shut at frost\nwitness\n").is_some());
        let claim = BoundClaim { entity: "kept".into(), context: "is:dawn:hot+is:frost:shut".into(), relation: "rule".into(), outcome: "is:market:open".into() };
        assert!(session.note_bound(b"when is:dawn:hot+is:frost:shut\nthen is:market:open\n", &[claim]).is_some());
        assert_eq!(session.ask("what is n1010 at market").unwrap().decision, "missing");
        let claim = BoundClaim { entity: "kept".into(), context: "is:dawn:hot+is:frost:shut".into(), relation: "rule".into(), outcome: "is:market:open".into() };
        assert!(session.note_bound(b"when is:dawn:hot+is:frost:shut\nthen is:market:open\nseal\n", &[claim]).is_some());
        let records = session.record_count();
        let asked = session.ask("what is n1010 at market").unwrap();
        assert_eq!(asked.decision, "licensed");
        assert_eq!(asked.surface, "n1010 is open at market");
        assert!(!asked.weights_loaded);
        let said = session.ask("n1010 is open at market").unwrap();
        assert_eq!(said.decision, "licensed");
        assert_eq!(said.surface, "n1010 is open at market");
        assert!(!said.weights_loaded);
        assert_eq!(session.record_count(), records);
        assert_eq!(session.live_witnesses("n1010", "market", "is", "open"), 0);
        assert_eq!(session.ask("what is n1010 at dawn").unwrap().decision, "reconstructed");
    }

    #[test]
    fn context_chooses_the_fact_and_two_facts_are_not_collapsed() {
        let ledger = seed_ledger();
        let mut residual = ActiveResidual::new(200_000);
        let dawn = serve(&LibrarianBrain, "what is oak at dawn", &ledger, &mut residual);
        let frost = serve(&LibrarianBrain, "what is oak at frost", &ledger, &mut residual);
        let both = serve(&LibrarianBrain, "what is oak", &ledger, &mut residual);
        let market = serve(&DoctorBrain, "what is oak at market", &ledger, &mut residual);
        assert_eq!(dawn.surface, "oak is hot at dawn");
        assert_eq!(frost.surface, "oak is cold at frost");
        assert_eq!(both.decision, Decision::Qualified);
        assert_eq!(both.surface, "oak is hot at dawn; oak is cold at frost");
        assert_eq!(market.decision, Decision::Missing);
        assert!(market.surface.is_empty());
        assert!(!market.weights_loaded);
        assert!(!market.stored);
        assert_eq!(residual.peak(), 0);
        let compatible = ledger_from(&["oak is hot at dawn", "oak is open at dawn"]);
        let both_at_dawn = serve(&LibrarianBrain, "what is oak at dawn", &compatible, &mut residual);
        assert_eq!(both_at_dawn.decision, Decision::Qualified);
        assert_eq!(both_at_dawn.surface, "oak is hot at dawn; oak is open at dawn");
        assert!(compatible.records.iter().all(|fact| fact.standing == "consistent"));
        let exclusive = ledger_from(&["oak is hot at dawn", "oak is cold at dawn"]);
        let refused = serve(&LibrarianBrain, "what is oak at dawn", &exclusive, &mut residual);
        assert_eq!(refused.decision, Decision::Refused);
        assert_eq!(retained(&exclusive, "oak", "dawn", "contradicted"), 2);
        let compound = ledger_from(&["oak is hot and shut at dawn"]);
        assert_eq!(serve(&LibrarianBrain, "what is oak at dawn", &compound, &mut residual).surface, "oak is hot and shut at dawn");
        let inside = ledger_from(&["oak is hot and cold at dawn"]);
        assert_eq!(inside.records[0].standing, "contradicted");
        assert_eq!(serve(&LibrarianBrain, "what is oak at dawn", &inside, &mut residual).decision, Decision::Refused);
        let separate = ledger_from(&["oak is hot at dawn", "oak is cold at frost"]);
        assert!(separate.records.iter().all(|fact| fact.standing == "consistent"));
        let denied_other = ledger_from(&["oak is not hot at dawn", "oak is cold at dawn"]);
        assert!(denied_other.records.iter().all(|fact| fact.standing == "consistent"));
        assert_eq!(
            serve(&LibrarianBrain, "what is oak at dawn", &denied_other, &mut residual).surface,
            "oak is cold at dawn; oak is not hot at dawn"
        );
        let repeated = ledger_from(&["kettle is shut", "kettle is shut"]);
        assert_eq!(repeated.records.len(), 1);
        assert_eq!(repeated.records[0].evidence, vec!["kettle is shut".to_string()]);
        let denial = ledger_from(&["oak is hot at dawn", "oak is not hot at dawn"]);
        let denied_step = serve(&LibrarianBrain, "what is oak at dawn", &denial, &mut residual);
        assert!(denial.records.iter().all(|fact| fact.standing == "contradicted"));
        assert_eq!(denied_step.decision, Decision::Refused);
        assert_eq!(denied_step.conflict, "hot denied");
        let mixed = ledger_from(&["oak is open at dawn", "oak is hot at dawn", "oak is cold at dawn"]);
        let mixed_step = serve(&DoctorBrain, "what is oak at dawn", &mixed, &mut residual);
        assert_eq!(mixed_step.surface, "oak is open at dawn");
        assert_eq!(mixed_step.conflict, "temperature cold/hot");
        assert!(!mixed_step.weights_loaded);
        let separate = ledger_from(&["oak is hot at dawn", "oak is not hot at dawn", "oak is cold at frost", "oak is not cold at frost"]);
        let separate_step = serve(&LibrarianBrain, "what is oak", &separate, &mut residual);
        assert_eq!(separate_step.conflict, "Dawn: hot denied. Frost: cold denied.");
        assert!(!separate_step.conflict.contains("temperature"));
        let recovered = ledger_from(&["oak is hot and open at dawn", "oak is cold at dawn"]);
        let recovered_step = serve(&DoctorBrain, "what is oak at dawn", &recovered, &mut residual);
        assert_eq!(recovered_step.surface, "oak is open at dawn");
        assert_eq!(recovered_step.conflict, "temperature cold/hot");
        assert!(!recovered_step.weights_loaded);
        let path = std::env::temp_dir().join(format!("maslow_v0107_corrupt_{}.json", std::process::id()));
        std::fs::write(
            &path,
            r#"[{"entity":"oak","context":"dawn","relation":"is","outcome":"hot","standing":"consistent","evidence":["oak is hot at dawn"]},{"entity":"oak","context":"dawn","relation":"is","outcome":"cold","standing":"consistent","evidence":["oak is cold at dawn"]},{"entity":"bell","context":"dawn","relation":"is","outcome":"hot","standing":"consistent","evidence":["not a sentence"]}]"#,
        )
        .unwrap();
        let repaired = load_ledger(&path).unwrap();
        assert!(repaired.records.iter().filter(|fact| fact.entity == "oak").all(|fact| fact.standing == "contradicted"));
        assert!(repaired.records.iter().any(|fact| fact.entity == "bell" && fact.standing == "unverified"));
        let repaired_step = serve(&LibrarianBrain, "what is oak at dawn", &repaired, &mut residual);
        assert_eq!(repaired_step.decision, Decision::Refused);
        assert_eq!(repaired_step.conflict, "temperature cold/hot");
        assert_eq!(serve(&LibrarianBrain, "what is bell at dawn", &repaired, &mut residual).decision, Decision::Refused);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn negation_is_retrieved_and_a_contradiction_is_kept_but_refused() {
        let ledger = seed_ledger();
        let mut residual = ActiveResidual::new(200_000);
        let negation = serve(&LibrarianBrain, "what is lamp at frost", &ledger, &mut residual);
        assert_eq!(negation.surface, "lamp is not hot at frost");
        assert!(!negation.weights_loaded);
        let denied = serve(&DoctorBrain, "what is river at storm", &ledger, &mut residual);
        let unknown = serve(&DoctorBrain, "what is bell at dawn", &ledger, &mut residual);
        assert_eq!(denied.decision, Decision::Refused);
        assert_eq!(unknown.decision, Decision::Refused);
        assert!(denied.surface.is_empty() && unknown.surface.is_empty());
        assert_eq!(retained(&ledger, "river", "storm", "contradicted"), 2);
        assert_eq!(retained(&ledger, "bell", "dawn", "unverified"), 1);
        let path = std::env::temp_dir().join(format!("maslow_v0105_ledger_{}.json", std::process::id()));
        save_ledger(&ledger, &path).unwrap();
        let loaded = load_ledger(&path).unwrap();
        assert_eq!(loaded.records, ledger.records);
        let again = serve(&LibrarianBrain, "what is river at storm", &loaded, &mut residual);
        assert_eq!(again.decision, Decision::Refused);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn an_unverified_compound_is_not_promoted_on_reload() {
        let path = std::env::temp_dir().join(format!("maslow_v0110_unverified_{}.json", std::process::id()));
        std::fs::write(
            &path,
            r#"[{"entity":"oak","context":"dawn","relation":"is","outcome":"hot+open","standing":"unverified","evidence":[]}]"#,
        )
        .unwrap();
        let loaded = load_ledger(&path).unwrap();
        assert_eq!(loaded.records.len(), 1);
        assert_eq!(loaded.records[0].outcome, "hot+open");
        assert_eq!(loaded.records[0].standing, "unverified");
        assert!(loaded.records[0].evidence.is_empty());
        let mut residual = ActiveResidual::new(200_000);
        let step = serve(&LibrarianBrain, "what is oak at dawn", &loaded, &mut residual);
        assert_eq!(step.decision, Decision::Refused);
        assert!(step.surface.is_empty());
        assert!(!step.weights_loaded);
        assert_eq!(residual.peak(), 0);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_stored_context_is_part_of_the_sentence() {
        assert_eq!(parse("oak is hot at dawn"), Some(skeleton("oak", "dawn", "is", "hot")));
        assert_eq!(render(&skeleton("oak", "dawn", "is", "hot")), "oak is hot at dawn");
        assert_eq!(parse("oak is not hot at dawn"), Some(skeleton("oak", "dawn", "is not", "hot")));
        assert_eq!(render(&skeleton("oak", "dawn", "is not", "hot")), "oak is not hot at dawn");
        assert_eq!(parse("oak is hot and shut at dawn"), Some(skeleton("oak", "dawn", "is", "hot+shut")));
        assert_eq!(render(&skeleton("oak", "dawn", "is", "hot+shut")), "oak is hot and shut at dawn");
    }

    #[test]
    fn every_canonical_sentence_matches_a_skeleton_the_parser_did_not_build() {
        let specs = canonical();
        assert_eq!(pattern_total(), CANONICAL_TOTAL);
        assert_eq!(specs.len(), CANONICAL_TOTAL);
        let unique: BTreeSet<&str> = specs.iter().map(|spec| spec.sentence.as_str()).collect();
        assert_eq!(unique.len(), CANONICAL_TOTAL);
        for spec in specs {
            assert_eq!(parse(&spec.sentence), Some(spec.skeleton.clone()));
            assert_eq!(render(&spec.skeleton), spec.sentence);
        }
    }

    #[test]
    fn a_sentence_longer_than_the_reader_is_still_weight_free() {
        let sentence = "oak holds kettle follows river at market";
        assert!(sentence.len() > 32);
        let parsed = parse(sentence).unwrap();
        assert_eq!(render(&parsed), sentence);
        let mut residual = ActiveResidual::new(200_000);
        let step = serve(&DoctorBrain, sentence, &seed_ledger(), &mut residual);
        assert_eq!(step.decision, Decision::Recognized);
        assert!(!step.weights_loaded);
        assert_eq!(residual.peak(), 0);
    }

    #[test]
    fn an_unknown_sentence_is_a_proposal_when_the_budget_fits_and_a_refusal_when_it_does_not() {
        let ledger = seed_ledger();
        let mut wide = ActiveResidual::new(200_000);
        let fit = serve(&LibrarianBrain, "dragon is hot", &ledger, &mut wide);
        assert_eq!(fit.decision, Decision::Proposal);
        assert!(!fit.stored);
        assert!(!fit.weights_loaded);
        assert_eq!(wide.peak(), LEADING_PARAMETERS);
        assert_eq!(wide.active(), 0);
        let mut tight = ActiveResidual::new(50_000);
        let refused = serve(&LibrarianBrain, "dragon is hot", &ledger, &mut tight);
        assert_eq!(refused.decision, Decision::BudgetRefusal);
        assert_eq!(tight.active(), 0);
        assert!(!tight.went_negative());
        assert!(tight.refused() >= 1);
    }

    #[test]
    fn both_brains_read_one_skeleton_and_a_candidate_does_not_promote() {
        let ledger = seed_ledger();
        let mut residual = ActiveResidual::new(200_000);
        let left = serve(&LibrarianBrain, "what is oak", &ledger, &mut residual);
        let right = serve(&DoctorBrain, "what is oak", &ledger, &mut residual);
        assert_eq!(left.surface, right.surface);
        assert_eq!(left.surface, "oak is hot at dawn; oak is cold at frost");
        assert_eq!(LibrarianBrain.required_specialists(), vec!["language"]);
        assert_eq!(DoctorBrain.required_specialists(), vec!["language"]);
        let ready = Promotion {
            compositional_better: true,
            active_within_baseline: true,
            no_regression: true,
            residual_ok: true,
            refusal_preserved: true,
        };
        assert!(ready.promoted());
        let this_run = Promotion {
            compositional_better: false,
            active_within_baseline: true,
            no_regression: false,
            residual_ok: true,
            refusal_preserved: true,
        };
        assert!(!this_run.promoted());
    }

    #[test]
    fn the_harness_does_not_replace_the_locked_reader() {
        let dir = std::env::temp_dir().join(format!("maslow_v0102_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("maslow_v0947_reader.safetensors"), b"leading-reader").unwrap();
        run(&dir).unwrap();
        assert_eq!(std::fs::read(dir.join("maslow_v0947_reader.safetensors")).unwrap(), b"leading-reader");
        let saved: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join(REPORT)).unwrap()).unwrap();
        assert_eq!(saved["protocol_ok"], true);
        assert_eq!(saved["promoted"], false);
        assert_eq!(saved["leading_reader"], LEADING_READER);
        assert_eq!(saved["recognized_weight_loads"], 0);
        assert_eq!(saved["weights_loaded"], 0);
        assert_eq!(saved["ood_stored"], 0);
        assert_eq!(saved["locked_reader_touched"], false);
        assert_eq!(saved["residual_negative"], false);
        assert_eq!(saved["parameter_peak_is"], "reservation");
        assert_eq!(saved["reader_loaded"], false);
        assert_eq!(saved["retrieval_by_context"], true);
        assert_eq!(saved["negation_retrieved"], true);
        assert_eq!(saved["contradiction_refused"], true);
        assert_eq!(saved["unverified_refused"], true);
        assert_eq!(saved["ledger_reloaded"], true);
        assert_eq!(saved["attribute_families"], true);
        assert_eq!(saved["semantic_consistency"], true);
        assert_eq!(saved["compositional_total"], CANONICAL_TOTAL);
        assert_eq!(saved["wide_budget"], WIDE_BUDGET);
        assert_eq!(saved["tight_budget"], TIGHT_BUDGET);
        assert_eq!(saved["compositional_weight_free"], saved["compositional_total"]);
        assert!(saved["length_over_32_total"].as_u64().unwrap() > 0);
        assert_eq!(saved["length_over_32_weight_free"], saved["length_over_32_total"]);
        assert!(saved["refusals_under_budget"].as_u64().unwrap() > 0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
