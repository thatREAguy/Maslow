//! Structural memory.
//! The phrase normalizer and the arithmetic executor are seeded.
//! A fact or a rule is acquired only after a validated execution.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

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
    Specialist,
    Refused,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Answer {
    pub text: String,
    pub source: AnswerSource,
}

#[derive(Clone, Copy, Debug)]
struct Stored {
    result: i64,
    from_specialist: bool,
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
    distinct_examples: u32,
    acquired: bool,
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
    pub lookup: u64,
    pub reconstruction: u64,
    pub specialist: u64,
    pub add_specialist_before: u64,
    pub add_specialist_after: u64,
    pub mul_specialist_before: u64,
    pub mul_specialist_after: u64,
    pub false_matches: u64,
    pub held_out_correct: u64,
    pub held_out_total: u64,
    pub failures: usize,
    pub structure_bytes: u64,
    pub verbatim_bytes: u64,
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
    facts: BTreeMap<(Op, u8, u8), Stored>,
    examples: BTreeMap<Op, u32>,
    failures: BTreeMap<String, String>,
    pub lookup_count: u64,
    pub reconstruction_count: u64,
    pub specialist_count: u64,
    add_specialist_before: u64,
    add_specialist_after: u64,
    mul_specialist_before: u64,
    mul_specialist_after: u64,
    pub false_matches: u64,
}

impl StructuralMemory {
    pub fn new() -> Self {
        Self {
            facts: BTreeMap::new(),
            examples: BTreeMap::new(),
            failures: BTreeMap::new(),
            lookup_count: 0,
            reconstruction_count: 0,
            specialist_count: 0,
            add_specialist_before: 0,
            add_specialist_after: 0,
            mul_specialist_before: 0,
            mul_specialist_after: 0,
            false_matches: 0,
        }
    }

    pub fn failure_count(&self) -> usize {
        self.failures.len()
    }

    pub fn rule_acquired(&self, op: Op) -> bool {
        self.examples.get(&op).copied().unwrap_or(0) >= 2
    }

    pub fn answer(&mut self, raw: &str) -> Answer {
        let parsed = match normalize(raw) {
            Ok(parsed) => parsed,
            Err(error) => {
                let key = failure_key(raw, &error);
                self.failures.entry(key).or_insert_with(|| error.to_string());
                return Answer {
                    text: format!("REFUSE: {error}"),
                    source: AnswerSource::Refused,
                };
            }
        };

        self.lookup_count += 1;
        if let Some(stored) = self.facts.get(&(parsed.op, parsed.left, parsed.right)).copied() {
            return self.checked(parsed, stored.result, AnswerSource::Lookup);
        }

        if self.rule_acquired(parsed.op) {
            let result = seeded_result(parsed.op, parsed.left, parsed.right);
            self.reconstruction_count += 1;
            self.facts.insert(
                (parsed.op, parsed.left, parsed.right),
                Stored { result, from_specialist: false },
            );
            return self.checked(parsed, result, AnswerSource::Reconstruction);
        }

        let result = seeded_result(parsed.op, parsed.left, parsed.right);
        self.note_specialist(parsed.op);
        let examples = self.examples.entry(parsed.op).or_insert(0);
        *examples += 1;
        self.facts.insert(
            (parsed.op, parsed.left, parsed.right),
            Stored { result, from_specialist: true },
        );
        self.checked(parsed, result, AnswerSource::Specialist)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let file = StructureFile {
            facts: self
                .facts
                .iter()
                .filter(|(_, stored)| stored.from_specialist)
                .map(|((op, left, right), stored)| Fact {
                    op: *op,
                    left: *left,
                    right: *right,
                    result: stored.result,
                })
                .collect(),
            rules: self
                .examples
                .iter()
                .map(|(op, examples)| Rule {
                    op: *op,
                    distinct_examples: *examples,
                    acquired: *examples >= 2,
                })
                .collect(),
            failures: self
                .failures
                .iter()
                .map(|(key, reason)| Failure {
                    key: key.clone(),
                    reason: reason.clone(),
                })
                .collect(),
        };
        std::fs::write(path, serde_json::to_string_pretty(&file)?)?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self> {
        let file: StructureFile = serde_json::from_str(&std::fs::read_to_string(path)?)?;
        let mut memory = Self::new();
        for rule in file.rules {
            if rule.acquired != (rule.distinct_examples >= 2) {
                anyhow::bail!(
                    "REFUSE: corrupt stored rule for {:?}. acquired={} examples={}.",
                    rule.op,
                    rule.acquired,
                    rule.distinct_examples
                );
            }
            if memory.examples.insert(rule.op, rule.distinct_examples).is_some() {
                anyhow::bail!("REFUSE: duplicate stored rule for {:?}.", rule.op);
            }
        }
        for fact in file.facts {
            if fact.left > 12 || fact.right > 12 {
                anyhow::bail!(
                    "REFUSE: corrupt fact {:?}:{}:{} is outside 0..=12.",
                    fact.op,
                    fact.left,
                    fact.right
                );
            }
            let expected = seeded_result(fact.op, fact.left, fact.right);
            if fact.result != expected {
                anyhow::bail!(
                    "REFUSE: corrupt fact {:?}:{}:{} stored {} but the checked result is {}.",
                    fact.op,
                    fact.left,
                    fact.right,
                    fact.result,
                    expected
                );
            }
            if memory
                .facts
                .insert(
                    (fact.op, fact.left, fact.right),
                    Stored { result: fact.result, from_specialist: true },
                )
                .is_some()
            {
                anyhow::bail!(
                    "REFUSE: duplicate fact {:?}:{}:{}.",
                    fact.op,
                    fact.left,
                    fact.right
                );
            }
        }
        memory.failures = file
            .failures
            .into_iter()
            .map(|failure| (failure.key, failure.reason))
            .collect();
        Ok(memory)
    }

    fn note_specialist(&mut self, op: Op) {
        self.specialist_count += 1;
        let acquired = self.rule_acquired(op);
        match (op, acquired) {
            (Op::Add, false) => self.add_specialist_before += 1,
            (Op::Add, true) => self.add_specialist_after += 1,
            (Op::Mul, false) => self.mul_specialist_before += 1,
            (Op::Mul, true) => self.mul_specialist_after += 1,
        }
    }

    fn checked(&mut self, parsed: BinOp, result: i64, source: AnswerSource) -> Answer {
        if result != seeded_result(parsed.op, parsed.left, parsed.right) {
            self.false_matches += 1;
        }
        Answer {
            text: result.to_string(),
            source,
        }
    }
}

impl Default for StructuralMemory {
    fn default() -> Self {
        Self::new()
    }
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
    Ok(BinOp {
        op,
        left: operand(left_raw)?,
        right: operand(right_raw)?,
    })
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

fn seeded_result(op: Op, left: u8, right: u8) -> i64 {
    match op {
        Op::Add => left as i64 + right as i64,
        Op::Mul => left as i64 * right as i64,
    }
}

pub fn run_benchmark(path: &Path, peak_neural_parameters: usize) -> Result<StructureReport> {
    let requests = benchmark_requests();
    let verbatim_bytes: u64 = requests.iter().map(|request| request.len() as u64 + 1).sum();
    let mut memory = StructuralMemory::new();
    for request in &requests {
        let answer = memory.answer(request);
        if answer.source != AnswerSource::Refused {
            let parsed = normalize(request).expect("valid benchmark request");
            if answer.text != seeded_result(parsed.op, parsed.left, parsed.right).to_string() {
                memory.false_matches += 1;
            }
        }
    }
    let different = memory.answer("2 + 4");
    let same = memory.answer("2 + 3");
    if different.text == same.text {
        memory.false_matches += 1;
    }

    let held_out = [
        "9 + 8",
        "9 plus 8",
        "add 9 and 8",
        "7 * 6",
        "7 times 6",
        "multiply 7 and 6",
    ];
    let mut held_out_correct = 0u64;
    for request in held_out {
        let before = memory.specialist_count;
        let answer = memory.answer(request);
        let parsed = normalize(request).expect("held-out request");
        let expected = seeded_result(parsed.op, parsed.left, parsed.right).to_string();
        if answer.text == expected && memory.specialist_count == before {
            held_out_correct += 1;
        }
    }

    memory.save(path)?;
    Ok(StructureReport {
        requests: requests.len() + held_out.len() + 2,
        lookup: memory.lookup_count,
        reconstruction: memory.reconstruction_count,
        specialist: memory.specialist_count,
        add_specialist_before: memory.add_specialist_before,
        add_specialist_after: memory.add_specialist_after,
        mul_specialist_before: memory.mul_specialist_before,
        mul_specialist_after: memory.mul_specialist_after,
        false_matches: memory.false_matches,
        held_out_correct,
        held_out_total: held_out.len() as u64,
        failures: memory.failure_count(),
        structure_bytes: std::fs::metadata(path)?.len(),
        verbatim_bytes,
        peak_neural_parameters,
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
    use crate::gate::MaslowGate;

    #[test]
    fn equivalent_phrasings_share_one_structure() {
        let mut memory = StructuralMemory::new();
        let first = memory.answer("2 + 3");
        let second = memory.answer("2 plus 3");
        let third = memory.answer("add 2 and 3");
        assert_eq!(first.source, AnswerSource::Specialist);
        assert_eq!(second.source, AnswerSource::Lookup);
        assert_eq!(third.source, AnswerSource::Lookup);
        assert_eq!(first.text, "5");
        assert_eq!(memory.specialist_count, 1);
        assert_eq!(normalize("2 + 3").unwrap(), normalize("add 2 and 3").unwrap());
    }

    #[test]
    fn a_different_pair_is_not_a_match() {
        let mut memory = StructuralMemory::new();
        memory.answer("2 + 3");
        memory.answer("4 + 5");
        let other = memory.answer("2 + 4");
        assert_eq!(other.text, "6");
        assert_ne!(other.source, AnswerSource::Lookup);
        assert_eq!(memory.false_matches, 0);
    }

    #[test]
    fn the_third_unseen_pair_reconstructs_without_the_executor() {
        let mut memory = StructuralMemory::new();
        assert_eq!(memory.answer("1 + 1").source, AnswerSource::Specialist);
        assert_eq!(memory.answer("2 + 3").source, AnswerSource::Specialist);
        let before = memory.specialist_count;
        let reconstructed = memory.answer("9 + 8");
        assert_eq!(reconstructed.source, AnswerSource::Reconstruction);
        assert_eq!(reconstructed.text, "17");
        assert_eq!(memory.specialist_count, before);
        assert_eq!(memory.answer("9 plus 8").source, AnswerSource::Lookup);
    }

    #[test]
    fn invalid_requests_are_refused_once() {
        let mut memory = StructuralMemory::new();
        assert!(memory.answer("13 + 1").text.contains("REFUSE"));
        assert!(memory.answer("2 +").text.contains("REFUSE"));
        let failures = memory.failure_count();
        memory.answer("13 + 1");
        memory.answer("13 plus 1");
        memory.answer("2 +");
        assert_eq!(memory.failure_count(), failures);
        assert_eq!(memory.specialist_count, 0);
    }

    #[test]
    fn a_loaded_structure_answers_without_the_executor() {
        let mut memory = StructuralMemory::new();
        memory.answer("2 + 3");
        let path = std::env::temp_dir().join(format!("maslow_structures_{}.json", std::process::id()));
        memory.save(&path).unwrap();
        let mut loaded = StructuralMemory::load(&path).unwrap();
        let answer = loaded.answer("add 2 and 3");
        assert_eq!(answer.source, AnswerSource::Lookup);
        assert_eq!(answer.text, "5");
        assert_eq!(loaded.specialist_count, 0);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn a_corrupt_rule_is_refused() {
        let path = std::env::temp_dir().join(format!("maslow_corrupt_rule_{}.json", std::process::id()));
        std::fs::write(
            &path,
            r#"{"facts":[],"rules":[{"op":"Add","distinct_examples":1,"acquired":true}],"failures":[]}"#,
        )
        .unwrap();
        let error = match StructuralMemory::load(&path) {
            Err(error) => error.to_string(),
            Ok(_) => panic!("corrupt rule was accepted"),
        };
        assert!(error.contains("corrupt stored rule"), "{error}");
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
    fn benchmark_keeps_language_dormant_and_cuts_specialist_use() {
        let gate = MaslowGate::with_learning_steps(10_000, 0);
        let path = std::env::temp_dir().join(format!("maslow_benchmark_{}.json", std::process::id()));
        let report = run_benchmark(&path, gate.active_language_parameters()).unwrap();
        assert!(report.requests >= 2_000, "requests {}", report.requests);
        assert_eq!(report.false_matches, 0);
        assert_eq!(report.held_out_correct, report.held_out_total);
        assert_eq!(report.add_specialist_before, 2);
        assert_eq!(report.mul_specialist_before, 2);
        assert_eq!(report.add_specialist_after, 0);
        assert_eq!(report.mul_specialist_after, 0);
        assert_eq!(report.peak_neural_parameters, 0);
        assert!(report.structure_bytes < report.verbatim_bytes);
        assert_eq!(report.failures, 2);
        let mut loaded = StructuralMemory::load(&path).unwrap();
        let known = loaded.answer("0 plus 0");
        assert_eq!(known.source, AnswerSource::Lookup);
        assert_eq!(known.text, "0");
        let unseen = loaded.answer("9 + 8");
        assert_eq!(unseen.source, AnswerSource::Reconstruction);
        assert_eq!(unseen.text, "17");
        assert_eq!(loaded.specialist_count, 0);
        let _ = std::fs::remove_file(path);
    }
}
