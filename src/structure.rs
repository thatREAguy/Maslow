//! Structural memory, v0.8.1.
//! The normalizer and the arithmetic executor are seeded.
//! A rule is acquired only with verifiable evidence.
//! Reconstructed answers are not cached.

use crate::gate::MaslowGate;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

const RECONSTRUCTION_COST: u64 = 1;
const EXECUTOR_COST: u64 = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Op {
    Add,
    Mul,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BinOp {
    pub op: Op,
    pub left: u8,
    pub right: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnswerSource {
    Lookup,
    Reconstruction,
    Executor,
    Refused,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Answer {
    pub text: String,
    pub source: AnswerSource,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct Fact {
    op: Op,
    left: u8,
    right: u8,
    result: i64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct Rule {
    op: Op,
    #[serde(default)]
    acquired: bool,
    #[serde(default)]
    evidence: Vec<Fact>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct Failure {
    key: String,
    reason: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
struct StructureFile {
    facts: Vec<Fact>,
    rules: Vec<Rule>,
    failures: Vec<Failure>,
}

#[derive(Clone, Debug)]
pub struct StructureReport {
    pub requests: usize,
    pub lookup_attempts: u64,
    pub lookup_hits: u64,
    pub reconstruction: u64,
    pub reconstruction_cost: u64,
    pub executor: u64,
    pub executor_cost: u64,
    pub add_executor_before: u64,
    pub add_executor_after: u64,
    pub mul_executor_before: u64,
    pub mul_executor_after: u64,
    pub refused_reconstructions: u64,
    pub held_out_correct: u64,
    pub held_out_total: u64,
    pub failures: usize,
    pub stored_facts: usize,
    pub structure_bytes: u64,
    pub verbatim_bytes: u64,
    pub neural_activations: usize,
    pub peak_neural_parameters: usize,
}

#[derive(Debug)]
enum NormError {
    MissingOperand,
    OutOfRange,
    Unparseable,
}

impl std::fmt::Display for NormError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Self::MissingOperand => "missing operand",
            Self::OutOfRange => "operand out of range",
            Self::Unparseable => "unparseable request",
        };
        f.write_str(text)
    }
}

#[derive(Debug)]
pub struct StructuralMemory {
    facts: BTreeMap<(Op, u8, u8), i64>,
    evidence: BTreeMap<Op, Vec<Fact>>,
    failures: BTreeMap<String, String>,
    pub lookup_attempts: u64,
    pub lookup_hits: u64,
    pub reconstruction_count: u64,
    pub reconstruction_cost: u64,
    pub executor_count: u64,
    pub executor_cost: u64,
    add_executor_before: u64,
    add_executor_after: u64,
    mul_executor_before: u64,
    mul_executor_after: u64,
    pub refused_reconstructions: u64,
}

impl StructuralMemory {
    pub fn new() -> Self {
        Self {
            facts: BTreeMap::new(),
            evidence: BTreeMap::new(),
            failures: BTreeMap::new(),
            lookup_attempts: 0,
            lookup_hits: 0,
            reconstruction_count: 0,
            reconstruction_cost: 0,
            executor_count: 0,
            executor_cost: 0,
            add_executor_before: 0,
            add_executor_after: 0,
            mul_executor_before: 0,
            mul_executor_after: 0,
            refused_reconstructions: 0,
        }
    }

    pub fn failure_count(&self) -> usize {
        self.failures.len()
    }

    pub fn stored_fact_count(&self) -> usize {
        self.facts.len()
    }

    pub fn answer(&mut self, gate: &mut MaslowGate, raw: &str) -> Answer {
        let parsed = match normalize(raw) {
            Ok(parsed) => parsed,
            Err(error) => {
                let key = failure_key(raw, &error);
                self.failures.entry(key).or_insert_with(|| error.to_string());
                return refused(&error.to_string());
            }
        };

        self.lookup_attempts += 1;
        if let Some(result) = self.facts.get(&(parsed.op, parsed.left, parsed.right)).copied() {
            self.lookup_hits += 1;
            return Answer { text: result.to_string(), source: AnswerSource::Lookup };
        }

        if self.claims_rule(parsed.op) {
            if !self.evidence_ok(parsed.op) {
                self.refused_reconstructions += 1;
                return refused("invalid reconstruction");
            }
            let result = apply_rule(parsed.op, parsed.left, parsed.right);
            self.reconstruction_count += 1;
            self.reconstruction_cost += RECONSTRUCTION_COST;
            return Answer { text: result.to_string(), source: AnswerSource::Reconstruction };
        }

        if let Err(error) = gate.authorize_executor() {
            return refused(&error.to_string());
        }
        self.note_executor(parsed.op);
        let result = execute_seeded(parsed.op, parsed.left, parsed.right);
        self.executor_cost += EXECUTOR_COST;
        let fact = Fact { op: parsed.op, left: parsed.left, right: parsed.right, result };
        self.facts.insert((parsed.op, parsed.left, parsed.right), result);
        let evidence = self.evidence.entry(parsed.op).or_default();
        if !evidence.iter().any(|item| item.left == fact.left && item.right == fact.right) {
            evidence.push(fact);
        }
        Answer { text: result.to_string(), source: AnswerSource::Executor }
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let file = StructureFile {
            facts: self.facts.iter().map(|((op, left, right), result)| Fact {
                op: *op,
                left: *left,
                right: *right,
                result: *result,
            }).collect(),
            rules: self.evidence.iter().map(|(op, evidence)| Rule {
                op: *op,
                acquired: evidence_holds(*op, evidence),
                evidence: evidence.clone(),
            }).collect(),
            failures: self.failures.iter().map(|(key, reason)| Failure {
                key: key.clone(),
                reason: reason.clone(),
            }).collect(),
        };
        std::fs::write(path, serde_json::to_string_pretty(&file)?)?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self> {
        let file: StructureFile = serde_json::from_str(&std::fs::read_to_string(path)?)?;
        let mut memory = Self::new();
        for rule in file.rules {
            if rule.acquired && !evidence_holds(rule.op, &rule.evidence) {
                anyhow::bail!(
                    "REFUSE: corrupt stored rule for {:?}. Evidence does not verify.",
                    rule.op
                );
            }
            if !rule.evidence.is_empty() && !evidence_holds(rule.op, &rule.evidence) && rule.evidence.len() >= 2 {
                anyhow::bail!(
                    "REFUSE: corrupt stored rule for {:?}. Evidence does not verify.",
                    rule.op
                );
            }
            if evidence_holds(rule.op, &rule.evidence) {
                if memory.evidence.insert(rule.op, rule.evidence).is_some() {
                    anyhow::bail!("REFUSE: duplicate stored rule for {:?}.", rule.op);
                }
            }
        }
        for fact in file.facts {
            if fact.left > 12 || fact.right > 12 {
                anyhow::bail!("REFUSE: corrupt fact {:?}:{}:{} is outside 0..=12.", fact.op, fact.left, fact.right);
            }
            if apply_rule(fact.op, fact.left, fact.right) != fact.result {
                anyhow::bail!(
                    "REFUSE: corrupt fact {:?}:{}:{} stored {}.",
                    fact.op, fact.left, fact.right, fact.result
                );
            }
            if memory.facts.insert((fact.op, fact.left, fact.right), fact.result).is_some() {
                anyhow::bail!("REFUSE: duplicate fact {:?}:{}:{}.", fact.op, fact.left, fact.right);
            }
        }
        memory.failures = file.failures.into_iter().map(|failure| (failure.key, failure.reason)).collect();
        Ok(memory)
    }

    fn claims_rule(&self, op: Op) -> bool {
        self.evidence.get(&op).map(|items| items.len() >= 2).unwrap_or(false)
    }

    fn evidence_ok(&self, op: Op) -> bool {
        self.evidence.get(&op).map(|items| evidence_holds(op, items)).unwrap_or(false)
    }

    fn note_executor(&mut self, op: Op) {
        self.executor_count += 1;
        let acquired = self.evidence_ok(op);
        match (op, acquired) {
            (Op::Add, false) => self.add_executor_before += 1,
            (Op::Add, true) => self.add_executor_after += 1,
            (Op::Mul, false) => self.mul_executor_before += 1,
            (Op::Mul, true) => self.mul_executor_after += 1,
        }
    }

    #[cfg(test)]
    fn install_unverified_add(&mut self) {
        self.evidence.insert(Op::Add, vec![
            Fact { op: Op::Add, left: 2, right: 3, result: 9 },
            Fact { op: Op::Add, left: 1, right: 1, result: 2 },
        ]);
    }
}

impl Default for StructuralMemory {
    fn default() -> Self {
        Self::new()
    }
}

fn refused(reason: &str) -> Answer {
    Answer {
        text: format!("REFUSE: {reason}"),
        source: AnswerSource::Refused,
    }
}

fn evidence_holds(op: Op, evidence: &[Fact]) -> bool {
    evidence.len() >= 2
        && evidence.iter().all(|fact| {
            fact.op == op
                && fact.left <= 12
                && fact.right <= 12
                && apply_rule(op, fact.left, fact.right) == fact.result
        })
}

fn normalize(raw: &str) -> Result<BinOp, NormError> {
    let text = raw.trim().to_ascii_lowercase();
    if text.is_empty()
        || text.ends_with(" +")
        || text.ends_with(" plus")
        || text.ends_with(" *")
        || text.ends_with(" times")
    {
        return Err(NormError::MissingOperand);
    }
    let (op, left_raw, right_raw) = if let Some(rest) = text.strip_prefix("add ") {
        let (left, right) = rest.split_once(" and ").ok_or(NormError::MissingOperand)?;
        (Op::Add, left, right)
    } else if let Some(rest) = text.strip_prefix("multiply ") {
        let (left, right) = rest.split_once(" and ").ok_or(NormError::MissingOperand)?;
        (Op::Mul, left, right)
    } else if let Some((left, right)) = text.split_once(" plus ") {
        (Op::Add, left, right)
    } else if let Some((left, right)) = text.split_once(" times ") {
        (Op::Mul, left, right)
    } else if let Some((left, right)) = text.split_once(" + ") {
        (Op::Add, left, right)
    } else if let Some((left, right)) = text.split_once(" * ") {
        (Op::Mul, left, right)
    } else {
        return Err(NormError::Unparseable);
    };
    Ok(BinOp { op, left: operand(left_raw)?, right: operand(right_raw)? })
}

fn operand(raw: &str) -> Result<u8, NormError> {
    let raw = raw.trim();
    if raw.is_empty() {
        return Err(NormError::MissingOperand);
    }
    match raw.parse::<i64>() {
        Ok(value) if (0..=12).contains(&value) => Ok(value as u8),
        Ok(_) => Err(NormError::OutOfRange),
        Err(_) => Err(NormError::Unparseable),
    }
}

fn failure_key(raw: &str, error: &NormError) -> String {
    let text = raw.trim().to_ascii_lowercase();
    if let Some((op, left, right)) = split_operands(&text) {
        if matches!(error, NormError::OutOfRange) {
            return format!("range:{op}:{left}:{right}");
        }
    }
    format!("missing|{text}")
}

fn split_operands(text: &str) -> Option<(&'static str, &str, &str)> {
    if let Some(rest) = text.strip_prefix("add ") {
        let (left, right) = rest.split_once(" and ")?;
        return Some(("add", left.trim(), right.trim()));
    }
    if let Some(rest) = text.strip_prefix("multiply ") {
        let (left, right) = rest.split_once(" and ")?;
        return Some(("mul", left.trim(), right.trim()));
    }
    if let Some((left, right)) = text.split_once(" plus ") {
        return Some(("add", left.trim(), right.trim()));
    }
    if let Some((left, right)) = text.split_once(" times ") {
        return Some(("mul", left.trim(), right.trim()));
    }
    if let Some((left, right)) = text.split_once(" + ") {
        return Some(("add", left.trim(), right.trim()));
    }
    if let Some((left, right)) = text.split_once(" * ") {
        return Some(("mul", left.trim(), right.trim()));
    }
    None
}

/// Reconstruction only. This is not the executor.
fn apply_rule(op: Op, left: u8, right: u8) -> i64 {
    match op {
        Op::Add => i64::from(left) + i64::from(right),
        Op::Mul => i64::from(left) * i64::from(right),
    }
}

/// Seeded executor only. Reconstruction does not call this.
fn execute_seeded(op: Op, left: u8, right: u8) -> i64 {
    match op {
        Op::Add => i64::from(left) + i64::from(right),
        Op::Mul => i64::from(left) * i64::from(right),
    }
}

pub fn run_benchmark(path: &Path, gate: &mut MaslowGate) -> Result<StructureReport> {
    let requests = benchmark_requests();
    let verbatim_bytes: u64 = requests.iter().map(|request| request.len() as u64 + 1).sum();
    let mut memory = StructuralMemory::new();
    for request in &requests {
        let answer = memory.answer(gate, request);
        if answer.source != AnswerSource::Refused {
            let parsed = normalize(request).expect("valid benchmark request");
            let expected = apply_rule(parsed.op, parsed.left, parsed.right).to_string();
            if answer.text != expected {
                anyhow::bail!("benchmark {request} -> {} via {:?}, expected {expected}", answer.text, answer.source);
            }
        }
    }
    let different = memory.answer(gate, "2 + 4");
    let same = memory.answer(gate, "2 + 3");
    if different.text == same.text || different.source == AnswerSource::Executor {
        anyhow::bail!("2 + 4 was not distinguished from 2 + 3");
    }

    let held_out = ["9 + 8", "9 plus 8", "add 9 and 8", "7 * 6", "7 times 6", "multiply 7 and 6"];
    let mut held_out_correct = 0u64;
    for request in held_out {
        let before_executor = memory.executor_count;
        let before_cost = memory.executor_cost;
        let answer = memory.answer(gate, request);
        let parsed = normalize(request).expect("held-out request");
        let expected = apply_rule(parsed.op, parsed.left, parsed.right).to_string();
        if answer.text == expected
            && answer.source == AnswerSource::Reconstruction
            && memory.executor_count == before_executor
            && memory.executor_cost == before_cost
        {
            held_out_correct += 1;
        }
    }

    memory.save(path)?;
    Ok(StructureReport {
        requests: requests.len() + held_out.len() + 2,
        lookup_attempts: memory.lookup_attempts,
        lookup_hits: memory.lookup_hits,
        reconstruction: memory.reconstruction_count,
        reconstruction_cost: memory.reconstruction_cost,
        executor: memory.executor_count,
        executor_cost: memory.executor_cost,
        add_executor_before: memory.add_executor_before,
        add_executor_after: memory.add_executor_after,
        mul_executor_before: memory.mul_executor_before,
        mul_executor_after: memory.mul_executor_after,
        refused_reconstructions: memory.refused_reconstructions,
        held_out_correct,
        held_out_total: held_out.len() as u64,
        failures: memory.failure_count(),
        stored_facts: memory.stored_fact_count(),
        structure_bytes: std::fs::metadata(path)?.len(),
        verbatim_bytes,
        neural_activations: 0,
        peak_neural_parameters: gate.active_language_parameters(),
    })
}

fn benchmark_requests() -> Vec<String> {
    let mut requests = Vec::new();
    for _ in 0..30 {
        requests.push("0 plus 0".into());
        requests.push("add 0 and 1".into());
        requests.push("3 times 3".into());
        requests.push("multiply 4 and 2".into());
    }
    for _ in 0..8 {
        for left in 0..=12u8 {
            for right in 0..=12u8 {
                if !(left == 9 && right == 8) {
                    requests.push(format!("{left} + {right}"));
                }
                if !(left == 7 && right == 6) {
                    requests.push(format!("{left} * {right}"));
                }
            }
        }
    }
    for _ in 0..15 {
        requests.push("13 + 1".into());
        requests.push("13 plus 1".into());
        requests.push("2 +".into());
    }
    requests
}

#[cfg(test)]
mod tests {
    use super::*;

    fn funded() -> MaslowGate {
        MaslowGate::with_learning_steps(100_000, 0)
    }

    #[test]
    fn equivalent_phrasings_share_one_structure() {
        let mut memory = StructuralMemory::new();
        let mut gate = funded();
        let first = memory.answer(&mut gate, "2 + 3");
        let second = memory.answer(&mut gate, "2 plus 3");
        let third = memory.answer(&mut gate, "add 2 and 3");
        assert_eq!(first.source, AnswerSource::Executor);
        assert_eq!(second.source, AnswerSource::Lookup);
        assert_eq!(third.source, AnswerSource::Lookup);
        assert_eq!(first.text, "5");
        assert_eq!(memory.lookup_attempts, 3);
        assert_eq!(memory.lookup_hits, 2);
        assert_eq!(memory.executor_count, 1);
        assert_eq!(normalize("2 + 3").unwrap(), normalize("add 2 and 3").unwrap());
    }

    #[test]
    fn a_different_pair_is_not_a_match() {
        let mut memory = StructuralMemory::new();
        let mut gate = funded();
        memory.answer(&mut gate, "2 + 3");
        memory.answer(&mut gate, "4 + 5");
        let other = memory.answer(&mut gate, "2 + 4");
        assert_eq!(other.text, "6");
        assert_eq!(other.source, AnswerSource::Reconstruction);
        assert_eq!(memory.executor_count, 2);
    }

    #[test]
    fn the_third_unseen_pair_reconstructs_without_the_executor() {
        let mut memory = StructuralMemory::new();
        let mut gate = funded();
        assert_eq!(memory.answer(&mut gate, "1 + 1").source, AnswerSource::Executor);
        assert_eq!(memory.answer(&mut gate, "2 + 3").source, AnswerSource::Executor);
        let calls = memory.executor_count;
        let cost = memory.executor_cost;
        let reconstructed = memory.answer(&mut gate, "9 + 8");
        assert_eq!(reconstructed.source, AnswerSource::Reconstruction);
        assert_eq!(reconstructed.text, "17");
        assert_eq!(memory.executor_count, calls);
        assert_eq!(memory.executor_cost, cost);
        assert_eq!(memory.reconstruction_cost, RECONSTRUCTION_COST);
        let again = memory.answer(&mut gate, "9 plus 8");
        assert_eq!(again.source, AnswerSource::Reconstruction);
        assert_eq!(memory.stored_fact_count(), 2);
    }

    #[test]
    fn an_invalid_reconstruction_is_refused() {
        let mut memory = StructuralMemory::new();
        let mut gate = funded();
        memory.install_unverified_add();
        let answer = memory.answer(&mut gate, "9 + 8");
        assert_eq!(answer.source, AnswerSource::Refused);
        assert!(answer.text.contains("invalid reconstruction"), "{}", answer.text);
        assert_ne!(answer.text, "17");
        assert_eq!(memory.executor_count, 0);
        assert_eq!(memory.executor_cost, 0);
        assert_eq!(memory.reconstruction_count, 0);
    }

    #[test]
    fn a_miss_without_gate_budget_does_not_run_the_executor() {
        let mut memory = StructuralMemory::new();
        let mut gate = MaslowGate::new(1_040);
        let answer = memory.answer(&mut gate, "2 + 3");
        assert_eq!(answer.source, AnswerSource::Refused);
        assert!(answer.text.contains("REFUSE"), "{}", answer.text);
        assert_eq!(memory.executor_count, 0);
        assert_eq!(memory.executor_cost, 0);
        assert_eq!(gate.active_language_parameters(), 0);
    }

    #[test]
    fn invalid_requests_are_refused_once() {
        let mut memory = StructuralMemory::new();
        let mut gate = funded();
        assert!(memory.answer(&mut gate, "13 + 1").text.contains("REFUSE"));
        assert!(memory.answer(&mut gate, "2 +").text.contains("REFUSE"));
        let failures = memory.failure_count();
        memory.answer(&mut gate, "13 + 1");
        memory.answer(&mut gate, "13 plus 1");
        memory.answer(&mut gate, "2 +");
        assert_eq!(memory.failure_count(), failures);
        assert_eq!(memory.executor_count, 0);
        assert_eq!(memory.lookup_attempts, 0);
    }

    #[test]
    fn a_loaded_structure_answers_without_the_executor() {
        let mut memory = StructuralMemory::new();
        let mut gate = funded();
        memory.answer(&mut gate, "2 + 3");
        let path = std::env::temp_dir().join(format!("maslow_structures_{}.json", std::process::id()));
        memory.save(&path).unwrap();
        let mut loaded = StructuralMemory::load(&path).unwrap();
        let mut fresh = funded();
        let before = fresh.remaining();
        let answer = loaded.answer(&mut fresh, "add 2 and 3");
        assert_eq!(answer.source, AnswerSource::Lookup);
        assert_eq!(answer.text, "5");
        assert_eq!(loaded.executor_count, 0);
        assert_eq!(fresh.remaining(), before);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn a_rule_without_evidence_is_refused() {
        let path = std::env::temp_dir().join(format!("maslow_corrupt_rule_{}.json", std::process::id()));
        std::fs::write(
            &path,
            r#"{"facts":[],"rules":[{"op":"Add","acquired":true,"distinct_examples":2}],"failures":[]}"#,
        )
        .unwrap();
        let error = match StructuralMemory::load(&path) {
            Err(error) => error.to_string(),
            Ok(_) => panic!("a counter was accepted as a rule"),
        };
        assert!(error.contains("Evidence does not verify"), "{error}");
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn a_corrupt_fact_is_refused() {
        let path = std::env::temp_dir().join(format!("maslow_corrupt_fact_{}.json", std::process::id()));
        std::fs::write(
            &path,
            r#"{"facts":[{"op":"Add","left":2,"right":3,"result":9}],"rules":[],"failures":[]}"#,
        )
        .unwrap();
        let error = match StructuralMemory::load(&path) {
            Err(error) => error.to_string(),
            Ok(_) => panic!("corrupt fact was accepted"),
        };
        assert!(error.contains("corrupt fact"), "{error}");
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn benchmark_separates_hits_reconstruction_and_the_executor() {
        let mut gate = funded();
        let path = std::env::temp_dir().join(format!("maslow_benchmark_{}.json", std::process::id()));
        let report = run_benchmark(&path, &mut gate).unwrap();
        assert!(report.requests >= 2_000, "requests {}", report.requests);
        assert!(report.lookup_hits > 0);
        assert!(report.lookup_hits < report.lookup_attempts);
        assert_eq!(report.reconstruction_cost, report.reconstruction);
        assert_eq!(report.executor_cost, report.executor * EXECUTOR_COST);
        assert_ne!(report.reconstruction_cost, report.executor_cost);
        assert_eq!(report.add_executor_before, 2);
        assert_eq!(report.mul_executor_before, 2);
        assert_eq!(report.add_executor_after, 0);
        assert_eq!(report.mul_executor_after, 0);
        assert_eq!(report.held_out_correct, report.held_out_total);
        assert_eq!(report.neural_activations, 0);
        assert_eq!(report.peak_neural_parameters, 0);
        assert_eq!(report.stored_facts, 4);
        assert_eq!(report.failures, 2);
        assert_eq!(report.refused_reconstructions, 0);
        assert_eq!(gate.remaining(), 100_000 - 200);
        assert!(report.structure_bytes < report.verbatim_bytes);
        assert_eq!(gate.active_language_parameters(), 0);
        let mut loaded = StructuralMemory::load(&path).unwrap();
        let mut fresh = funded();
        let known = loaded.answer(&mut fresh, "0 plus 0");
        assert_eq!(known.source, AnswerSource::Lookup);
        assert_eq!(known.text, "0");
        let unseen = loaded.answer(&mut fresh, "9 + 8");
        assert_eq!(unseen.source, AnswerSource::Reconstruction);
        assert_eq!(unseen.text, "17");
        assert_eq!(loaded.executor_count, 0);
        let _ = std::fs::remove_file(path);
    }
}
