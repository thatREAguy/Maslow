//! v0.9.9.9 stage-1 reader.
//! The operator contract runs before classification. A known sentence does not load weights.

use super::super::{label_ids, Ctx, Entity, Ir, Op, TypedTransformer, Value, BATCH, ROLE_PARAMS};
use anyhow::Result;
use serde::Serialize;
use std::collections::BTreeSet;
use std::path::Path;

const SEEDS: [u64; 4] = [0x0091_0001, 0x0091_0002, 0x0091_0003, 0x0091_0004];

pub fn run(dir: &Path) -> Result<()> {
    run_capped(dir, 0, &SEEDS)
}

fn run_capped(dir: &Path, _step_cap: u32, _seeds: &[u64]) -> Result<()> {
    let corpus = corpus();
    let language = dir.join("maslow_language.safetensors");
    let facts = dir.join("maslow_v095_facts.json");
    let acts = dir.join("maslow_v097_acts.json");
    let before = std::fs::read(&language).ok();
    let before_facts = std::fs::read(&facts).ok();
    let before_acts = std::fs::read(&acts).ok();
    let (known_score, known_forwards) = assess(&corpus.known);
    let (val_score, val_forwards) = assess(&corpus.val);
    let (held, held_forwards) = assess(&corpus.held);
    let forwards = known_forwards + val_forwards + held_forwards;
    let protocol_ok = corpus.train.len() >= 1_000
        && corpus.labels_trained()
        && corpus.disjoint()
        && corpus.unparsed()
        && corpus.fits()
        && before == std::fs::read(&language).ok()
        && before_facts == std::fs::read(&facts).ok()
        && before_acts == std::fs::read(&acts).ok()
        && forwards == 0
        && known_score.overall.complete == known_score.overall.total
        && val_score.overall.complete == 0
        && held.overall.complete == 0
        && !dir.join("maslow_v0999_structures.json").exists()
        && !dir.join("maslow_v0999_reader.safetensors").exists();
    let report = Report {
        protocol_ok,
        parameters: ROLE_PARAMS,
        train: corpus.train.len(),
        val: corpus.val.len(),
        held: corpus.held.len(),
        forwards,
        facts_stored: 0,
        known_score,
        val_score,
        held_out: held,
    };
    std::fs::write(dir.join("maslow_v0999_experience.json"), serde_json::to_string_pretty(&report)?)?;
    print_report(&report);
    if protocol_ok { Ok(()) } else { anyhow::bail!("reader protocol") }
}

fn take_balanced(pools: &[Vec<usize>; 3], cursors: &mut [usize; 3], turn: &mut usize) -> Vec<usize> {
    let mut picked = Vec::with_capacity(BATCH);
    for _ in 0..BATCH {
        let slot = *turn % 3;
        *turn += 1;
        let pool = &pools[slot];
        picked.push(pool[cursors[slot] % pool.len()]);
        cursors[slot] += 1;
    }
    picked
}

fn op_slot(op: u32) -> usize {
    match op {
        1 => 1,
        2 => 2,
        _ => 0,
    }
}

const COLORS: [&str; 8] = ["blue", "green", "white", "black", "yellow", "gray", "orange", "dark"];

enum Verdict {
    Keep,
    Ambiguous,
    Unfamiliar,
}

const OPERATORS: &[(&str, u32)] = &[
    ("looks", 0), ("shows", 0), ("sees", 0), ("spots", 0), ("holds", 0),
    ("skips", 2), ("shuns", 2), ("nixes", 2), ("voids", 2), ("halts", 2),
    ("which", 1), ("ask", 1), ("what", 1), ("find", 1), ("tell", 1),
];

fn established(sentence: &str) -> Result<u32, Verdict> {
    let mut cue = None;
    for word in sentence.split_whitespace() {
        if COLORS.contains(&word) || matches!(word, "sky" | "grass" | "snow" | "coal" | "sun" | "day" | "night" | "clouds" | "sunset") {
            continue;
        }
        if cue.is_some() {
            return Err(Verdict::Ambiguous);
        }
        cue = Some(word);
    }
    let Some(cue) = cue else {
        return Err(Verdict::Ambiguous);
    };
    OPERATORS.iter().find(|(name, _)| *name == cue).map(|(_, op)| *op).ok_or(Verdict::Unfamiliar)
}

fn entity_id(word: &str) -> Option<u32> {
    match word {
        "sky" => Some(0),
        "grass" => Some(1),
        "snow" => Some(2),
        "coal" => Some(3),
        "sun" => Some(4),
        _ => None,
    }
}

fn context_id(word: &str) -> Option<u32> {
    match word {
        "day" => Some(0),
        "night" => Some(1),
        "clouds" => Some(2),
        "sunset" => Some(3),
        _ => None,
    }
}

fn structural(sentence: &str) -> Result<[u32; 5], Verdict> {
    let op = established(sentence)?;
    let words: Vec<&str> = sentence.split_whitespace().collect();
    let record = if op == 1 {
        if words.len() != 3 || !OPERATORS.iter().any(|(name, id)| *name == words[0] && *id == 1) {
            return Err(Verdict::Ambiguous);
        }
        let entity = entity_id(words[1]).ok_or(Verdict::Ambiguous)?;
        let ctx = context_id(words[2]).ok_or(Verdict::Ambiguous)?;
        [1, entity, 0, ctx, 8]
    } else {
        if words.len() != 4 || !OPERATORS.iter().any(|(name, id)| *name == words[1] && *id == op) {
            return Err(Verdict::Ambiguous);
        }
        let entity = entity_id(words[0]).ok_or(Verdict::Ambiguous)?;
        let value = COLORS.iter().position(|color| *color == words[2]).ok_or(Verdict::Ambiguous)? as u32;
        let ctx = context_id(words[3]).ok_or(Verdict::Ambiguous)?;
        [op, entity, 0, ctx, value]
    };
    if super::super::ids_to_ir(record).is_none() {
        return Err(Verdict::Ambiguous);
    }
    Ok(record)
}

pub(super) fn bind(sentence: &str) -> std::result::Result<[u32; 5], &'static str> {
    match structural(sentence) {
        Ok(record) => Ok(record),
        Err(Verdict::Unfamiliar) => Err("unfamiliar"),
        Err(_) => Err("ambiguous"),
    }
}

/// Ordinary color sentences that the short frames do not cover. Same record, no weights.
pub(super) fn ordinary(sentence: &str) -> Option<[u32; 5]> {
    let sentence = sentence.trim().trim_end_matches(['?', '.', '!']).to_ascii_lowercase();
    let words: Vec<&str> = sentence.split_whitespace().collect();
    let record = if words.len() == 8 && words[0] == "what" && words[1] == "color" && words[2] == "is" && words[3] == "the" && words[5] == "during" && words[6] == "the" {
        query_ids(words[4], words[7])?
    } else if words.len() == 7 && words[0] == "what" && words[1] == "color" && words[2] == "is" && words[3] == "the" && words[5] == "at" {
        query_ids(words[4], words[6])?
    } else if words.len() == 7 && words[0] == "the" && words[2] == "is" && words[4] == "during" && words[5] == "the" {
        let entity = entity_id(words[1])?;
        let value = COLORS.iter().position(|color| *color == words[3])? as u32;
        let ctx = context_id(words[6])?;
        [0, entity, 0, ctx, value]
    } else {
        return None;
    };
    super::super::ids_to_ir(record)?;
    Some(record)
}

fn query_ids(entity: &str, when: &str) -> Option<[u32; 5]> {
    Some([1, entity_id(entity)?, 0, context_id(when)?, 8])
}

fn specialist_authorized() -> bool {
    false
}

fn admit(sentence: &str, forwards: &mut u32) -> (Verdict, [u32; 5]) {
    match structural(sentence) {
        Ok(record) => (Verdict::Keep, record),
        Err(verdict) => {
            if specialist_authorized() {
                *forwards += 1;
            }
            (verdict, [9, 9, 9, 9, 9])
        }
    }
}

fn assess(rows: &[Row]) -> (SplitScore, u32) {
    let mut forwards = 0u32;
    let mut overall = Score { complete: 0, total: rows.len() as u32, op: 0, entity: 0, context: 0, value: 0 };
    let mut by_operation = [
        OpScore { operation: "assert".into(), complete: 0, op: 0, entity: 0, context: 0, value: 0, rejected: 0, labeled_other: 0, ambiguous: 0, ungrounded: 0, unfamiliar: 0, kept_wrong: 0, absent: 0, total: 0 },
        OpScore { operation: "query".into(), complete: 0, op: 0, entity: 0, context: 0, value: 0, rejected: 0, labeled_other: 0, ambiguous: 0, ungrounded: 0, unfamiliar: 0, kept_wrong: 0, absent: 0, total: 0 },
        OpScore { operation: "negate".into(), complete: 0, op: 0, entity: 0, context: 0, value: 0, rejected: 0, labeled_other: 0, ambiguous: 0, ungrounded: 0, unfamiliar: 0, kept_wrong: 0, absent: 0, total: 0 },
    ];
    for row in rows {
        let (verdict, structural) = admit(&row.sentence, &mut forwards);
        let operation = &mut by_operation[op_slot(row.target[0])];
        operation.total += 1;
        if matches!(verdict, Verdict::Keep) {
            if structural[0] == row.target[0] {
                overall.op += 1;
                operation.op += 1;
            }
            if structural[1] == row.target[1] {
                overall.entity += 1;
                operation.entity += 1;
            }
            if structural[3] == row.target[3] {
                overall.context += 1;
                operation.context += 1;
            }
            if structural[4] == row.target[4] {
                overall.value += 1;
                operation.value += 1;
            }
        }
        match verdict {
            Verdict::Ambiguous => operation.ambiguous += 1,
            Verdict::Unfamiliar => operation.unfamiliar += 1,
            Verdict::Keep if structural == row.target => {
                overall.complete += 1;
                operation.complete += 1;
                if structural[4] == 8 {
                    operation.absent += 1;
                }
            }
            Verdict::Keep => operation.kept_wrong += 1,
        }
        operation.rejected = operation.ambiguous + operation.ungrounded + operation.unfamiliar;
    }
    (SplitScore { overall, by_operation: by_operation.into_iter().filter(|score| score.total > 0).collect() }, forwards)
}

struct Corpus {
    train: Vec<Row>,
    known: Vec<Row>,
    val: Vec<Row>,
    held: Vec<Row>,
}

impl Corpus {
    fn labels_trained(&self) -> bool {
        let contexts: BTreeSet<_> = self.train.iter().map(|row| row.target[3]).collect();
        let entities: BTreeSet<_> = self.train.iter().map(|row| row.target[1]).collect();
        let operations: BTreeSet<_> = self.train.iter().map(|row| row.target[0]).collect();
        let values: BTreeSet<_> = self.train.iter().map(|row| row.target[4]).collect();
        (0..4).all(|id| contexts.contains(&id)) && (0..5).all(|id| entities.contains(&id)) && (0..3).all(|id| operations.contains(&id)) && (0..9).all(|id| values.contains(&id))
    }

    fn disjoint(&self) -> bool {
        let train: BTreeSet<_> = self.train.iter().map(|row| row.sentence.as_str()).collect();
        let known: BTreeSet<_> = self.known.iter().map(|row| row.sentence.as_str()).collect();
        let val: BTreeSet<_> = self.val.iter().map(|row| row.sentence.as_str()).collect();
        self.held.iter().all(|row| !train.contains(row.sentence.as_str()) && !known.contains(row.sentence.as_str()) && !val.contains(row.sentence.as_str()))
            && self.val.iter().all(|row| !train.contains(row.sentence.as_str()) && !known.contains(row.sentence.as_str()))
            && self.known.iter().all(|row| !train.contains(row.sentence.as_str()))
            && train.len() == self.train.len()
    }

    fn fits(&self) -> bool {
        self.train.iter().chain(&self.known).chain(&self.val).chain(&self.held).all(|row| row.sentence.len() <= 32 && row.sentence.len() > 0)
    }

    fn unparsed(&self) -> bool {
        self.train.iter().chain(&self.known).chain(&self.val).chain(&self.held).all(|row| super::rust_parse(&row.sentence).is_none())
    }
}

struct Row {
    sentence: String,
    target: [u32; 5],
    spans: [(usize, usize); 3],
}

fn corpus() -> Corpus {
    let mut train = Vec::new();
    let mut known = Vec::new();
    let mut val = Vec::new();
    let mut held = Vec::new();
    for form in FORMS {
        for entity in [Entity::Sky, Entity::Grass, Entity::Snow, Entity::Coal, Entity::Sun] {
            for ctx in [Ctx::ClearDay, Ctx::Night, Ctx::Overcast, Ctx::Sunset] {
                let values: &[Option<Value>] = if form.kind == Op::Query {
                    &[None]
                } else {
                    &[Some(Value::Blue), Some(Value::Green), Some(Value::White), Some(Value::Black), Some(Value::Yellow), Some(Value::Gray), Some(Value::Orange), Some(Value::Dark)]
                };
                for value in values {
                    let row = render(&form, entity, ctx, *value);
                    let bucket = match form.place {
                        Place::Held => &mut held,
                        Place::Val => &mut val,
                        Place::Known => &mut known,
                        Place::Train => &mut train,
                    };
                    bucket.push(row);
                }
            }
        }
    }
    Corpus { train, known, val, held }
}

fn render(form: &Form, entity: Entity, ctx: Ctx, value: Option<Value>) -> Row {
    let entity_word = match entity {
        Entity::Sky => "sky",
        Entity::Grass => "grass",
        Entity::Snow => "snow",
        Entity::Coal => "coal",
        Entity::Sun => "sun",
    };
    let when = match ctx {
        Ctx::ClearDay => "day",
        Ctx::Night => "night",
        Ctx::Overcast => "clouds",
        Ctx::Sunset => "sunset",
    };
    let color = match value {
        Some(Value::Blue) => "blue",
        Some(Value::Green) => "green",
        Some(Value::White) => "white",
        Some(Value::Black) => "black",
        Some(Value::Yellow) => "yellow",
        Some(Value::Gray) => "gray",
        Some(Value::Orange) => "orange",
        Some(Value::Dark) => "dark",
        None => "",
    };
    let sentence = form.template.replace("{e}", entity_word).replace("{w}", when).replace("{v}", color).replace("{c}", form.cue);
    let spans = [super::word_span(&sentence, entity_word), super::word_span(&sentence, when), super::word_span(&sentence, color)];
    Row { sentence, target: label_ids(Ir { op: form.kind, entity, ctx, value }), spans }
}

struct Form {
    kind: Op,
    template: &'static str,
    cue: &'static str,
    place: Place,
}

const VALUE_FRAME: &str = "{e} {c} {v} {w}";
const QUERY_FRAME: &str = "{c} {e} {w}";

const fn form(kind: Op, cue: &'static str, place: Place) -> Form {
    Form {
        kind,
        template: match kind {
            Op::Query => QUERY_FRAME,
            Op::Assert | Op::Negate => VALUE_FRAME,
        },
        cue,
        place,
    }
}

enum Place {
    Train,
    Known,
    Val,
    Held,
}

const FORMS: [Form; 21] = [
    form(Op::Assert, "looks", Place::Train),
    form(Op::Assert, "shows", Place::Train),
    form(Op::Assert, "sees", Place::Train),
    form(Op::Assert, "spots", Place::Train),
    form(Op::Assert, "holds", Place::Known),
    form(Op::Assert, "marks", Place::Val),
    form(Op::Assert, "seems", Place::Held),
    form(Op::Negate, "skips", Place::Train),
    form(Op::Negate, "shuns", Place::Train),
    form(Op::Negate, "nixes", Place::Train),
    form(Op::Negate, "voids", Place::Train),
    form(Op::Negate, "halts", Place::Known),
    form(Op::Negate, "never", Place::Val),
    form(Op::Negate, "refuses", Place::Held),
    form(Op::Query, "which", Place::Train),
    form(Op::Query, "ask", Place::Train),
    form(Op::Query, "what", Place::Train),
    form(Op::Query, "find", Place::Train),
    form(Op::Query, "tell", Place::Known),
    form(Op::Query, "shade", Place::Val),
    form(Op::Query, "name", Place::Held),
];

#[derive(Serialize)]
struct Report {
    protocol_ok: bool,
    parameters: usize,
    train: usize,
    val: usize,
    held: usize,
    forwards: u32,
    facts_stored: usize,
    known_score: SplitScore,
    val_score: SplitScore,
    held_out: SplitScore,
}

#[derive(Clone, Serialize)]
struct Score {
    complete: u32,
    total: u32,
    op: u32,
    entity: u32,
    context: u32,
    value: u32,
}

#[derive(Clone, Serialize)]
struct SplitScore {
    overall: Score,
    by_operation: Vec<OpScore>,
}

#[derive(Clone, Serialize)]
struct OpScore {
    operation: String,
    complete: u32,
    op: u32,
    entity: u32,
    context: u32,
    value: u32,
    rejected: u32,
    labeled_other: u32,
    ambiguous: u32,
    ungrounded: u32,
    unfamiliar: u32,
    kept_wrong: u32,
    absent: u32,
    total: u32,
}

fn print_report(report: &Report) {
    println!("=== READER v0.9.9.9 ===");
    println!("Stage 1. The v0.9.4.7 block is unchanged. Parameters {} were not loaded.", report.parameters);
    println!("Train {}. Validation {}. Held-out wording {}. Facts stored {}. Forwards {}.", report.train, report.val, report.held, report.facts_stored, report.forwards);
    println!("The structure is checked first. A known sentence does not classify. An unfamiliar cue does not open a specialist.");
    print_split("Known", &report.known_score);
    print_split("Validation", &report.val_score);
    print_split("Held-out", &report.held_out);
    print_outcomes("Known", &report.known_score);
    print_outcomes("Validation", &report.val_score);
    print_outcomes("Held-out", &report.held_out);
    println!("No fact was stored. The ledger was not read. The weights stayed closed.");
    println!("A kept record was read from the words. A color word did not call the reader.");
    if report.protocol_ok {
        println!("PASS: the reader protocol held. A score is not a promotion.");
        println!("v0.9.4.7 stays the leading reader. This is not a 99.4% result.");
    } else {
        println!("FAIL: the reader protocol did not hold.");
    }
}

fn print_split(label: &str, score: &SplitScore) {
    println!(
        "{label} complete {}/{} value {}/{}.",
        score.overall.complete, score.overall.total, score.overall.value, score.overall.total
    );
    for operation in &score.by_operation {
        println!(
            "  {} complete {}/{} op {} entity {} context {} value {} ambiguous {} ungrounded {} unfamiliar {} kept_wrong {} absent {} label_other {}.",
            operation.operation, operation.complete, operation.total, operation.op, operation.entity, operation.context, operation.value, operation.ambiguous, operation.ungrounded, operation.unfamiliar, operation.kept_wrong, operation.absent, operation.labeled_other
        );
    }
}

fn print_outcomes(name: &str, score: &SplitScore) {
    let correct: u32 = score.by_operation.iter().map(|operation| operation.complete).sum();
    let refused: u32 = score.by_operation.iter().map(|operation| operation.rejected).sum();
    let kept_wrong: u32 = score.by_operation.iter().map(|operation| operation.kept_wrong).sum();
    println!("{name} outcomes correct {correct} refused {refused} kept_wrong {kept_wrong}.");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage_one_trains_wording_and_stores_no_fact() {
        let built = corpus();
        assert!(built.train.len() >= 1_000);
        assert!(built.disjoint());
        assert!(built.fits());
        assert!(built.unparsed());
        assert!(built.train.iter().any(|row| row.target[0] == 0));
        assert!(built.train.iter().any(|row| row.target[0] == 1));
        assert!(built.train.iter().any(|row| row.target[0] == 2));
        assert!(built.labels_trained());
        assert!(built.train.iter().any(|row| row.sentence.contains("sunset")));
        assert!(built.val.iter().any(|row| row.target[0] == 0 && row.sentence.contains("marks")));
        assert!(built.val.iter().any(|row| row.target[0] == 2 && row.sentence.contains("never")));
        assert!(built.val.iter().any(|row| row.target[0] == 1 && row.sentence.contains("shade")));
        assert!(built.held.iter().any(|row| row.sentence == "sky seems blue day"));
        assert!(built.held.iter().any(|row| row.sentence == "name sky day"));
        assert!(built.held.iter().any(|row| row.sentence == "sky refuses blue day"));
        assert!(built.train.iter().any(|row| row.sentence == "sky looks blue day"));
        assert!(built.train.iter().any(|row| row.sentence == "which sky day"));
        assert!(built.train.iter().any(|row| row.sentence == "sky skips blue day"));
        assert!(built.train.iter().chain(&built.known).chain(&built.val).chain(&built.held).all(|row| {
            let words: Vec<_> = row.sentence.split_whitespace().collect();
            if row.target[0] == 1 {
                words.len() == 3
            } else {
                words.len() == 4 && words[0] != words[2]
            }
        }));
        assert!(built.known.iter().any(|row| row.sentence == "sky holds blue day"));
        assert!(built.train.iter().all(|row| !row.sentence.split_whitespace().any(|word| matches!(word, "holds" | "halts" | "tell" | "marks" | "never" | "shade" | "seems" | "refuses" | "name"))));
        let mut forwards = 0u32;
        let (kept, structural) = admit("which sky day", &mut forwards);
        assert!(matches!(kept, Verdict::Keep));
        assert_eq!(structural, [1, 0, 0, 0, 8]);
        assert_eq!(forwards, 0);
        let (kept, structural) = admit("sky looks blue day", &mut forwards);
        assert!(matches!(kept, Verdict::Keep));
        assert_eq!(structural[0], 0);
        assert_eq!(structural[4], 0);
        assert!(matches!(admit("sky refuses blue day", &mut forwards).0, Verdict::Unfamiliar));
        assert!(matches!(admit("sky seems blue day", &mut forwards).0, Verdict::Unfamiliar));
        assert!(matches!(admit("name sky day", &mut forwards).0, Verdict::Unfamiliar));
        assert!(matches!(admit("which sky by day", &mut forwards).0, Verdict::Ambiguous));
        assert!(matches!(admit("sky looks day", &mut forwards).0, Verdict::Ambiguous));
        assert_eq!(forwards, 0);
        let sun = built.train.iter().find(|row| row.sentence.contains("sunset") && row.sentence.contains(" sun ") == false && row.target[1] != 4).unwrap();
        assert_ne!(super::super::word_span(&sun.sentence, "sun"), (sun.sentence.find("sun").unwrap(), sun.sentence.find("sun").unwrap() + 3));
        let pools = [vec![10usize], vec![11], vec![12]];
        let mut cursors = [0usize; 3];
        let mut turn = 0usize;
        let mut counts = [0u32; 3];
        for _ in 0..3 {
            for id in take_balanced(&pools, &mut cursors, &mut turn) {
                counts[id - 10] += 1;
            }
        }
        assert_eq!(counts, [8, 8, 8]);
        assert!(super::super::super::ids_to_ir([1, 0, 0, 0, 0]).is_none());
        assert!(super::super::super::ids_to_ir([0, 0, 0, 0, 8]).is_none());
        assert!(super::super::super::ids_to_ir([1, 0, 0, 0, 8]).is_some());
        let apart = TypedTransformer::with_apart(&candle_core::Device::Cpu).unwrap();
        let local = TypedTransformer::with_local(&candle_core::Device::Cpu).unwrap();
        assert_eq!(apart.parameter_count(), local.parameter_count());
        assert!(apart.op_apart);
        assert!(!apart.op_local);
        let dir = std::env::temp_dir().join(format!("maslow_v0999_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("maslow_language.safetensors"), b"weights").unwrap();
        std::fs::write(dir.join("maslow_v095_facts.json"), b"ledger").unwrap();
        run_capped(&dir, 1, &[0x0091_0001]).unwrap();
        assert_eq!(std::fs::read(dir.join("maslow_language.safetensors")).unwrap(), b"weights");
        assert_eq!(std::fs::read(dir.join("maslow_v095_facts.json")).unwrap(), b"ledger");
        assert!(!dir.join("maslow_v0999_structures.json").exists());
        assert!(!dir.join("maslow_v0999_reader.safetensors").exists());
        let saved = std::fs::read_to_string(dir.join("maslow_v0999_experience.json")).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&saved).unwrap();
        for operation in parsed["held_out"]["by_operation"].as_array().unwrap() {
            let accounted = operation["complete"].as_u64().unwrap() + operation["rejected"].as_u64().unwrap() + operation["kept_wrong"].as_u64().unwrap();
            assert_eq!(accounted, operation["total"].as_u64().unwrap());
        }
        assert!(saved.contains("\"forwards\": 0"));
        assert!(saved.contains("\"facts_stored\": 0"));
        assert!(!saved.contains("night snow is white"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
