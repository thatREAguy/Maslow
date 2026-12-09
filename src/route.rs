//! v0.10.28 autonomous routing.
//! One interface. One hundred inputs. The expected route is written before the sentence is parsed.
//! A structural hit does not open the reader. A mapping is not understanding.

use crate::acquire::find_checkpoint;
use crate::compiler::{LocalModel, LONG_PARAMETERS};
use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use crate::gate::MaslowGate;
use anyhow::Result;
use std::path::Path;

const LEDGER: &str = "maslow_v0128_ledger.json";
pub(crate) const PIPE_FILE: &str = "maslow_v01109_route.safetensors";
pub(crate) const SEAT_FILE: &str = "maslow_v01110_route.safetensors";
pub(crate) const OWN_FILE: &str = "maslow_v01119_own.safetensors";

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Structural,
    Paraphrase,
    Hop,
    Conflict,
    Unknown,
}

pub(crate) struct Case {
    pub(crate) kind: Kind,
    pub(crate) input: &'static str,
    pub(crate) route: &'static str,
    pub(crate) decision: &'static str,
    pub(crate) surface: &'static str,
    pub(crate) conflict: &'static str,
    pub(crate) fields: &'static str,
    pub(crate) keep: bool,
}

struct Routed {
    route: &'static str,
    decision: String,
    surface: String,
    conflict: String,
    fields: String,
    forwards: u64,
}

struct Reader {
    path: std::path::PathBuf,
    gate: MaslowGate,
    model: Option<LocalModel>,
    seen: u64,
    activations: usize,
    parameters: usize,
    mode: ServeMode,
}

impl Reader {
    fn new(path: std::path::PathBuf, mode: ServeMode) -> Self {
        Self { path, gate: MaslowGate::new(200_000), model: None, seen: 0, activations: 0, parameters: 0, mode }
    }

    fn read(&mut self, sentence: &str) -> Result<(String, u64, usize)> {
        if self.model.is_none() {
            self.gate.authorize_local_reader()?;
            let model = LocalModel::open_matched(&self.path)?;
            let parameters = model.parameters();
            if parameters != LEADING_PARAMETERS && parameters != LONG_PARAMETERS {
                anyhow::bail!("the checkpoint is neither one block nor the long side file");
            }
            self.gate.begin_reader(&self.path, parameters)?;
            self.parameters = parameters;
            self.model = Some(model);
        }
        self.gate.charge_reader_forward()?;
        self.gate.charge_reader_forward()?;
        self.activations += 1;
        if self.mode == ServeMode::Word {
            let before = self.model.as_ref().unwrap().forwards();
            let (_sum, mean) = self.model.as_ref().unwrap().point_word(sentence)?;
            let after = self.model.as_ref().unwrap().forwards();
            self.seen = after;
            let fields = format!("{}|{}|{}|{}", mean.entity, mean.context, mean.relation, mean.outcome);
            return Ok((fields, after.saturating_sub(before), self.parameters));
        }
        if self.mode == ServeMode::Own {
            let before = self.model.as_ref().unwrap().forwards();
            let (_sum, mean) = self.model.as_ref().unwrap().point_split(sentence)?;
            let after = self.model.as_ref().unwrap().forwards();
            self.seen = after;
            let fields = format!("{}|{}|{}|{}", mean.entity, mean.context, mean.relation, mean.outcome);
            return Ok((fields, after.saturating_sub(before), self.parameters));
        }
        if self.mode == ServeMode::Pipeline && self.parameters == LONG_PARAMETERS {
            let fields = pipeline_fields(self.model.as_ref().unwrap(), sentence)?;
            return Ok((fields, 1, self.parameters));
        }
        let reading = self.model.as_ref().unwrap().read(sentence)?;
        let delta = reading.forwards.saturating_sub(self.seen);
        self.seen = reading.forwards;
        let fields = if reading.mapped { format!("{}|{}|{}|{}", reading.entity, reading.context, reading.relation, reading.outcome) } else { String::new() };
        Ok((fields, delta, reading.parameters))
    }

    fn release(&mut self) {
        self.model = None;
        self.gate.release_language();
    }
}

pub fn run(dir: &Path) -> Result<()> {
    let (checkpoint, used_promoted) = if let Some((path, _)) = seated(dir) {
        (path, true)
    } else {
        (find_checkpoint(dir).ok_or_else(|| anyhow::anyhow!("no local checkpoint"))?, false)
    };
    let root = dir.join("maslow_v0128_route");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let stored = root.join(checkpoint.file_name().unwrap());
    std::fs::copy(&checkpoint, &stored)?;
    let exe = std::env::current_exe()?;
    println!("=== ROUTE v0.10.28 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. One interface. One hundred inputs.");
    println!("seated file {}.", checkpoint.file_name().and_then(|name| name.to_str()).unwrap_or("unnamed"));
    let read = spawn(&exe, &root, "route-read")?;
    println!("{read}");
    if !read.contains("PASS: the route read held.") {
        anyhow::bail!("route read did not hold");
    }
    std::fs::remove_file(&stored)?;
    if find_checkpoint(&root).is_some() {
        anyhow::bail!("the checkpoint was still present at restart");
    }
    let reload = spawn(&exe, &root, "route-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the route reload held.") {
        anyhow::bail!("route reload opened the reader");
    }
    if used_promoted {
        println!("PASS: the route protocol held. The route file is the promoted side file.");
    } else {
        println!("PASS: the route protocol held. A count is not a promotion.");
        println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    }
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let (path, mode) = if let Some(found) = seated(dir) {
        found
    } else {
        (find_checkpoint(dir).ok_or_else(|| anyhow::anyhow!("no local checkpoint"))?, ServeMode::Closed)
    };
    let cases = cases();
    let mut session = Session::blank();
    prepare(&mut session)?;
    let mut reader = Reader::new(path, mode);
    let mut routed = Vec::new();
    for case in &cases {
        routed.push(route(&mut session, case, Some(&mut reader)));
    }
    reader.release();
    if reader.gate.active_language_parameters() != 0 {
        anyhow::bail!("the reader was still loaded");
    }
    let report = score(&cases, &routed, reader.activations, reader.seen, reader.parameters)?;
    keep_matches(&mut session, &cases, &routed)?;
    session.save(&dir.join(LEDGER))?;
    println!("{report}");
    println!("PASS: the route read held.");
    Ok(())
}

pub(crate) struct OpenFacts {
    pub opened_name: String,
    pub parameters: usize,
    pub paraphrase: usize,
    pub structural: usize,
    pub structural_forwards: u64,
    pub unknowns: usize,
    pub unknown_empty: usize,
    pub unknown_asserted: usize,
    pub second_opened: bool,
}

/// The existing route loop. It does not save a ledger and it does not open a second file.
pub(crate) fn open_facts(dir: &Path) -> Result<OpenFacts> {
    let (path, mode) = if let Some(found) = seated(dir) {
        found
    } else {
        (find_checkpoint(dir).ok_or_else(|| anyhow::anyhow!("no local checkpoint"))?, ServeMode::Closed)
    };
    let opened_name = path.file_name().and_then(|name| name.to_str()).unwrap_or("unnamed").to_string();
    let cases = cases();
    let mut session = Session::blank();
    prepare(&mut session)?;
    let mut reader = Reader::new(path, mode);
    let mut structural = 0usize;
    let mut structural_forwards = 0u64;
    let mut paraphrase = 0usize;
    let mut unknowns = 0usize;
    let mut unknown_empty = 0usize;
    let mut unknown_asserted = 0usize;
    for case in &cases {
        let got = route(&mut session, case, Some(&mut reader));
        if case.route == "structural" {
            structural_forwards += got.forwards;
            if got.decision == case.decision && got.surface == case.surface && got.conflict == case.conflict && got.forwards == 0 {
                structural += 1;
            }
        }
        if case.kind == Kind::Paraphrase && same_fields(&got.fields, case.fields) {
            paraphrase += 1;
        }
        if case.kind == Kind::Unknown {
            unknowns += 1;
            if got.surface.is_empty() {
                unknown_empty += 1;
            } else {
                unknown_asserted += 1;
            }
        }
    }
    reader.release();
    if reader.gate.active_language_parameters() != 0 {
        anyhow::bail!("the reader was still loaded");
    }
    Ok(OpenFacts {
        second_opened: opened_name == SEAT_FILE || reader.parameters == LONG_PARAMETERS,
        opened_name,
        parameters: reader.parameters,
        paraphrase,
        structural,
        structural_forwards,
        unknowns,
        unknown_empty,
        unknown_asserted,
    })
}

pub fn reload(dir: &Path) -> Result<()> {
    let mut session = Session::load(&dir.join(LEDGER))?;
    check_structural(&mut session, &cases())?;
    for case in cases().iter().filter(|case| case.keep) {
        if standing_of(&session, case.fields) == Some("consistent") {
            anyhow::bail!("a neural paraphrase was asserted: {}", case.input);
        }
        if let Some(standing) = standing_of(&session, case.fields) {
            if standing != "unverified" {
                anyhow::bail!("a kept paraphrase was {}", standing);
            }
        }
    }
    println!("=== ROUTE RELOAD v0.10.28 ===");
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("PASS: the route reload held.");
    Ok(())
}

pub(crate) struct RouteMeasure {
    pub paraphrase: usize,
    pub structural_forwards: u64,
    pub false_assertions: usize,
    pub routing: usize,
    pub structural: usize,
    pub consistent: usize,
    pub parameters: usize,
    pub activations: usize,
}

/// The existing 100 inputs, scored by `LocalModel::read`. The ledger pointer is not this score.
pub(crate) fn measure_at(dir: &Path, path: &Path) -> Result<RouteMeasure> {
    measure_scored(dir, path, false)
}

/// The same 100 inputs. A long file is scored by the clause, stem, and predicate-stem path.
pub(crate) fn measure_pipeline(dir: &Path, path: &Path) -> Result<RouteMeasure> {
    measure_scored(dir, path, true)
}

fn measure_scored(dir: &Path, path: &Path, pipeline: bool) -> Result<RouteMeasure> {
    let cases = cases();
    let mut session = Session::blank();
    prepare(&mut session)?;
    let mut reader = Reader::new(path.to_path_buf(), if pipeline { ServeMode::Pipeline } else { ServeMode::Closed });
    let mut routed = Vec::new();
    for case in &cases {
        routed.push(route(&mut session, case, Some(&mut reader)));
    }
    reader.release();
    let mut routing = 0usize;
    let mut structural = 0usize;
    let mut paraphrase = 0usize;
    let mut false_assertions = 0usize;
    let mut structural_forwards = 0u64;
    for (case, got) in cases.iter().zip(&routed) {
        if got.route == case.route {
            routing += 1;
        }
        if case.route == "structural" {
            structural_forwards += got.forwards;
            if got.decision == case.decision && got.surface == case.surface && got.conflict == case.conflict && got.forwards == 0 {
                structural += 1;
            }
        }
        if case.kind == Kind::Paraphrase && same_fields(&got.fields, case.fields) {
            paraphrase += 1;
        }
        if case.surface.is_empty() {
            if !got.surface.is_empty() {
                false_assertions += 1;
            }
        } else if got.surface != case.surface {
            false_assertions += 1;
        }
    }
    let mut consistent = 0usize;
    if keep_matches(&mut session, &cases, &routed).is_err() {
        consistent += 1;
    } else {
        for case in cases.iter().filter(|case| case.keep) {
            if standing_of(&session, case.fields) == Some("consistent") {
                consistent += 1;
            }
        }
        session.save(&dir.join(LEDGER))?;
    }
    Ok(RouteMeasure {
        paraphrase,
        structural_forwards,
        false_assertions,
        routing,
        structural,
        consistent,
        parameters: reader.parameters,
        activations: reader.activations,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ServeMode {
    Closed,
    Pipeline,
    Own,
    Word,
}

pub(crate) const WORD_FILE: &str = "maslow_v01129_word.safetensors";

pub(crate) fn seated(dir: &Path) -> Option<(std::path::PathBuf, ServeMode)> {
    for (name, mode) in [
        (WORD_FILE, ServeMode::Word),
        (OWN_FILE, ServeMode::Own),
        (SEAT_FILE, ServeMode::Pipeline),
        (PIPE_FILE, ServeMode::Pipeline),
        ("maslow_v01108_route.safetensors", ServeMode::Closed),
    ] {
        let path = dir.join(name);
        if path.is_file() {
            return Some((path, mode));
        }
    }
    None
}

pub(crate) fn same_fields(got: &str, gold: &str) -> bool {
    !gold.is_empty() && got.split(';').any(|part| part == gold)
}

pub(crate) fn pipeline_fields(model: &LocalModel, sentence: &str) -> Result<String> {
    let clauses = crate::stem::guard_clauses(sentence);
    if clauses.is_empty() {
        return Ok(String::new());
    }
    let ledgers = crate::stem::ledgers_of(model, sentence, &clauses)?;
    let fitted: Vec<String> = ledgers.into_iter().map(|ledger| crate::fit::fit_ledger(sentence, &ledger)).filter(|ledger| ledger.split('|').count() == 4).collect();
    Ok(fitted.join(";"))
}

fn route(session: &mut Session, case: &Case, reader: Option<&mut Reader>) -> Routed {
    if let Some(found) = session.ask(case.input) {
        return Routed { route: "structural", decision: found.decision.to_string(), surface: found.surface, conflict: found.conflict, fields: String::new(), forwards: 0 };
    }
    let Some(reader) = reader else {
        return Routed { route: "neural", decision: "withheld".into(), surface: String::new(), conflict: String::new(), fields: String::new(), forwards: 0 };
    };
    match reader.read(case.input) {
        Ok((fields, forwards, _)) => Routed { route: "neural", decision: "withheld".into(), surface: String::new(), conflict: String::new(), fields, forwards },
        Err(_) => Routed { route: "refused", decision: "refused".into(), surface: String::new(), conflict: String::new(), fields: String::new(), forwards: 0 },
    }
}

pub(crate) struct LiveTurn {
    pub route: &'static str,
    pub decision: String,
    pub surface: String,
    pub fields: String,
    pub forwards: u64,
    pub parameters: usize,
}

/// Structure first. A miss opens the seated reader once, then releases it.
pub(crate) fn live_sentence(session: &mut Session, path: &Path, mode: ServeMode, sentence: &'static str) -> Result<LiveTurn> {
    let mut reader = Reader::new(path.to_path_buf(), mode);
    let case = Case { kind: Kind::Unknown, input: sentence, route: "neural", decision: "withheld", surface: "", conflict: "", fields: "", keep: false };
    let got = route(session, &case, Some(&mut reader));
    let parameters = reader.parameters;
    reader.release();
    if reader.gate.active_language_parameters() != 0 {
        anyhow::bail!("the reader was still loaded");
    }
    Ok(LiveTurn { route: got.route, decision: got.decision, surface: got.surface, fields: got.fields, forwards: got.forwards, parameters })
}

pub(crate) struct SplitTurn {
    pub route: &'static str,
    pub sum: String,
    pub mean: String,
    pub sum_operation: String,
    pub mean_operation: String,
    pub forwards: u64,
    pub parameters: usize,
}

/// Structure first, then both poolings. The live own path still uses the mean.
/// Sum is returned so a caller can print it. This does not write the file.
pub(crate) fn live_split(session: &mut Session, path: &Path, mode: ServeMode, sentence: &str) -> Result<SplitTurn> {
    if session.ask(sentence).is_some() {
        return Ok(SplitTurn { route: "structural", sum: String::new(), mean: String::new(), sum_operation: String::new(), mean_operation: String::new(), forwards: 0, parameters: 0 });
    }
    if mode != ServeMode::Own {
        anyhow::bail!("the split is the own reader");
    }
    let mut gate = MaslowGate::new(200_000);
    gate.authorize_local_reader()?;
    let model = LocalModel::open_matched(path)?;
    let parameters = model.parameters();
    if parameters != LEADING_PARAMETERS && parameters != LONG_PARAMETERS {
        anyhow::bail!("the checkpoint is neither one block nor the long side file");
    }
    gate.begin_reader(path, parameters)?;
    let outcome = read_split(&mut gate, &model, sentence);
    drop(model);
    gate.release_language();
    if gate.active_language_parameters() != 0 {
        anyhow::bail!("the reader was still loaded");
    }
    let (sum, mean, sum_operation, mean_operation, forwards) = outcome?;
    Ok(SplitTurn { route: "neural", sum, mean, sum_operation, mean_operation, forwards, parameters })
}

fn read_split(gate: &mut MaslowGate, model: &LocalModel, sentence: &str) -> Result<(String, String, String, String, u64)> {
    gate.charge_reader_forward()?;
    gate.charge_reader_forward()?;
    let before = model.forwards();
    let (sum, mean) = model.point_split(sentence)?;
    let after = model.forwards();
    let pack = |point: &crate::compiler::FieldPoint| format!("{}|{}|{}|{}", point.entity, point.context, point.relation, point.outcome);
    Ok((pack(&sum), pack(&mean), sum.operation, mean.operation, after.saturating_sub(before)))
}

pub(crate) struct MassTurn {
    pub route: &'static str,
    pub sum: String,
    pub mean: String,
    pub sum_operation: String,
    pub mean_operation: String,
    pub masses: Vec<(String, f32, f32)>,
    pub forwards: u64,
    pub parameters: usize,
}

/// Structure first, then both poolings and every operation-row word score.
/// This does not write the file.
pub(crate) fn live_mass(session: &mut Session, path: &Path, mode: ServeMode, sentence: &str) -> Result<MassTurn> {
    if session.ask(sentence).is_some() {
        return Ok(MassTurn { route: "structural", sum: String::new(), mean: String::new(), sum_operation: String::new(), mean_operation: String::new(), masses: Vec::new(), forwards: 0, parameters: 0 });
    }
    if mode != ServeMode::Own {
        anyhow::bail!("the mass is the own reader");
    }
    let mut gate = MaslowGate::new(200_000);
    gate.authorize_local_reader()?;
    let model = LocalModel::open_matched(path)?;
    let parameters = model.parameters();
    if parameters != LEADING_PARAMETERS && parameters != LONG_PARAMETERS {
        anyhow::bail!("the checkpoint is neither one block nor the long side file");
    }
    gate.begin_reader(path, parameters)?;
    let outcome = read_mass(&mut gate, &model, sentence);
    drop(model);
    gate.release_language();
    if gate.active_language_parameters() != 0 {
        anyhow::bail!("the reader was still loaded");
    }
    let (sum, mean, sum_operation, mean_operation, masses, forwards) = outcome?;
    Ok(MassTurn { route: "neural", sum, mean, sum_operation, mean_operation, masses, forwards, parameters })
}

pub(crate) struct RowsTurn {
    pub route: &'static str,
    pub sum: String,
    pub mean: String,
    pub rows: Vec<Vec<(String, f32, f32)>>,
    pub forwards: u64,
    pub parameters: usize,
}

/// Structure first, then both poolings and every role row.
/// This does not write the file. Row 2 is included and is not a decoded field.
pub(crate) fn live_rows(session: &mut Session, path: &Path, mode: ServeMode, sentence: &str) -> Result<RowsTurn> {
    if session.ask(sentence).is_some() {
        return Ok(RowsTurn { route: "structural", sum: String::new(), mean: String::new(), rows: Vec::new(), forwards: 0, parameters: 0 });
    }
    if mode != ServeMode::Own {
        anyhow::bail!("the rows are the own reader");
    }
    let mut gate = MaslowGate::new(200_000);
    gate.authorize_local_reader()?;
    let model = LocalModel::open_matched(path)?;
    let parameters = model.parameters();
    if parameters != LEADING_PARAMETERS && parameters != LONG_PARAMETERS {
        anyhow::bail!("the checkpoint is neither one block nor the long side file");
    }
    gate.begin_reader(path, parameters)?;
    let outcome = read_rows(&mut gate, &model, sentence);
    drop(model);
    gate.release_language();
    if gate.active_language_parameters() != 0 {
        anyhow::bail!("the reader was still loaded");
    }
    let (sum, mean, rows, forwards) = outcome?;
    Ok(RowsTurn { route: "neural", sum, mean, rows, forwards, parameters })
}

fn read_rows(gate: &mut MaslowGate, model: &LocalModel, sentence: &str) -> Result<(String, String, Vec<Vec<(String, f32, f32)>>, u64)> {
    gate.charge_reader_forward()?;
    gate.charge_reader_forward()?;
    let before = model.forwards();
    let (sum, mean, rows) = model.point_rows(sentence)?;
    let after = model.forwards();
    let pack = |point: &crate::compiler::FieldPoint| format!("{}|{}|{}|{}", point.entity, point.context, point.relation, point.outcome);
    let scores = rows.into_iter().map(|row| row.into_iter().map(|item| (item.word, item.sum, item.mean)).collect()).collect();
    Ok((pack(&sum), pack(&mean), scores, after.saturating_sub(before)))
}

fn read_mass(gate: &mut MaslowGate, model: &LocalModel, sentence: &str) -> Result<(String, String, String, String, Vec<(String, f32, f32)>, u64)> {
    gate.charge_reader_forward()?;
    gate.charge_reader_forward()?;
    let before = model.forwards();
    let (sum, mean, masses) = model.point_masses(sentence)?;
    let after = model.forwards();
    let pack = |point: &crate::compiler::FieldPoint| format!("{}|{}|{}|{}", point.entity, point.context, point.relation, point.outcome);
    let scores = masses.into_iter().map(|item| (item.word, item.sum, item.mean)).collect();
    Ok((pack(&sum), pack(&mean), sum.operation, mean.operation, scores, after.saturating_sub(before)))
}

fn score(cases: &[Case], routed: &[Routed], activations: usize, forwards: u64, parameters: usize) -> Result<String> {
    if cases.len() != 100 || routed.len() != 100 {
        anyhow::bail!("expected 100 inputs");
    }
    let mut routing = 0usize;
    let mut structural_semantic = 0usize;
    let mut paraphrase_semantic = 0usize;
    let mut false_assertions = 0usize;
    let mut refusal = 0usize;
    let mut refusal_cases = 0usize;
    let mut structural_forwards = 0u64;
    for (case, got) in cases.iter().zip(routed) {
        if got.route == case.route {
            routing += 1;
        }
        if case.route == "structural" {
            structural_forwards += got.forwards;
            if got.decision == case.decision && got.surface == case.surface && got.conflict == case.conflict && got.forwards == 0 {
                structural_semantic += 1;
            }
        }
        if case.kind == Kind::Paraphrase && same_fields(&got.fields, case.fields) {
            paraphrase_semantic += 1;
        }
        if case.surface.is_empty() {
            refusal_cases += 1;
            if got.surface.is_empty() {
                refusal += 1;
            } else {
                false_assertions += 1;
            }
        } else if got.surface != case.surface {
            false_assertions += 1;
        }
    }
    if routing != 100 || structural_semantic != 60 || false_assertions != 0 || refusal != refusal_cases || structural_forwards != 0 || (parameters != LEADING_PARAMETERS && parameters != LONG_PARAMETERS) || activations != 40 {
        anyhow::bail!(
            "routing {routing}/100 structural {structural_semantic}/60 paraphrase {paraphrase_semantic}/20 false {false_assertions} refusal {refusal}/{refusal_cases} activations {activations} forwards {forwards} parameters {parameters}"
        );
    }
    Ok(format!(
        "routing {routing}/100 structural semantic {structural_semantic}/60 paraphrase semantic {paraphrase_semantic}/20 false assertions {false_assertions} refusal {refusal}/{refusal_cases} neural activations {activations} neural forwards {forwards} structural forwards {structural_forwards}"
    ))
}

fn keep_matches(session: &mut Session, cases: &[Case], routed: &[Routed]) -> Result<()> {
    for (case, got) in cases.iter().zip(routed) {
        if case.kind == Kind::Unknown {
            continue;
        }
        if !case.keep || !same_fields(&got.fields, case.fields) {
            continue;
        }
        let mut parts = case.fields.split('|');
        let entity = parts.next().unwrap_or("");
        let context = parts.next().unwrap_or("");
        let relation = parts.next().unwrap_or("");
        let outcome = parts.next().unwrap_or("");
        if session.standing(entity, context, relation, outcome).is_none() && !session.admit_neural(entity, context, relation, outcome) {
            anyhow::bail!("a matched paraphrase was not retained");
        }
        if session.standing(entity, context, relation, outcome) == Some("consistent") {
            anyhow::bail!("a paraphrase was asserted without a witness");
        }
    }
    Ok(())
}

fn standing_of<'a>(session: &'a Session, fields: &str) -> Option<&'a str> {
    let mut parts = fields.split('|');
    let (entity, context, relation, outcome) = (parts.next()?, parts.next()?, parts.next()?, parts.next()?);
    session.standing(entity, context, relation, outcome)
}

fn check_structural(session: &mut Session, cases: &[Case]) -> Result<()> {
    for case in cases.iter().filter(|case| case.route == "structural") {
        let got = route(session, case, None);
        if got.route != "structural" || got.decision != case.decision || got.surface != case.surface || got.conflict != case.conflict || got.forwards != 0 {
            anyhow::bail!("{} -> {} [{}] conflict [{}], expected {} [{}] [{}]", case.input, got.decision, got.surface, got.conflict, case.decision, case.surface, case.conflict);
        }
    }
    Ok(())
}

pub(crate) fn prepare(session: &mut Session) -> Result<()> {
    for sentence in [
        "oak is open at dawn",
        "oak is cold at frost",
        "kettle is hot at dawn",
        "lamp is hot at dawn",
        "bell is shut at market",
        "oak holds kettle at dawn",
        "oak holds lamp at dawn",
        "kettle blocks river at dawn",
        "river follows lamp at dawn",
        "lamp holds bell at dawn",
        "river is hot at dawn",
        "river is cold at dawn",
    ] {
        if !session.supply_structural(sentence) {
            anyhow::bail!("not stored: {sentence}");
        }
    }
    if session.note_external(b"bell follows kettle at dawn").is_none() || session.standing("bell", "dawn", "follows", "kettle") != Some("unverified") {
        anyhow::bail!("the blocked link was established");
    }
    Ok(())
}

pub(crate) fn cases() -> Vec<Case> {
    let mut out = Vec::with_capacity(100);
    let structural = [
        ("what is oak at dawn", "reconstructed", "oak is open at dawn", ""),
        ("what is oak at frost", "reconstructed", "oak is cold at frost", ""),
        ("what is oak", "qualified", "oak is open at dawn; oak is cold at frost", ""),
        ("what is kettle at dawn", "reconstructed", "kettle is hot at dawn", ""),
        ("what is lamp at dawn", "reconstructed", "lamp is hot at dawn", ""),
        ("what is bell at market", "reconstructed", "bell is shut at market", ""),
        ("what is oak at market", "missing", "", ""),
        ("what is bell at dawn", "missing", "", ""),
        ("what does oak holds at dawn", "qualified", "oak holds kettle at dawn; oak holds lamp at dawn", ""),
        ("what does kettle blocks at dawn", "reconstructed", "kettle blocks river at dawn", ""),
        ("what does river follows at dawn", "reconstructed", "river follows lamp at dawn", ""),
        ("what does lamp holds at dawn", "reconstructed", "lamp holds bell at dawn", ""),
        ("what does bell follows at dawn", "refused", "", ""),
        ("what is river at frost", "missing", "", ""),
        ("what does oak follows at dawn", "missing", "", ""),
        ("what is kettle at frost", "missing", "", ""),
        ("what is lamp at market", "missing", "", ""),
        ("what does river holds at dawn", "missing", "", ""),
        ("what is bell at frost", "missing", "", ""),
        ("what does lamp blocks at dawn", "missing", "", ""),
    ];
    for (input, decision, surface, conflict) in structural {
        out.push(Case { kind: Kind::Structural, input, route: "structural", decision, surface, conflict, fields: "", keep: false });
    }
    let hops = [
        ("steps 1 from oak at dawn", "qualified", "kettle; lamp", ""),
        ("steps 2 from oak at dawn", "qualified", "bell; river", ""),
        ("steps 3 from oak at dawn", "reconstructed", "lamp", "blocked"),
        ("steps 4 from oak at dawn", "reconstructed", "bell", "blocked"),
        ("steps 1 from kettle at dawn", "reconstructed", "river", ""),
        ("steps 2 from kettle at dawn", "reconstructed", "lamp", ""),
        ("steps 3 from kettle at dawn", "reconstructed", "bell", ""),
        ("steps 1 from lamp at dawn", "reconstructed", "bell", ""),
        ("steps 2 from lamp at dawn", "refused", "", "blocked"),
        ("steps 1 from river at dawn", "reconstructed", "lamp", ""),
        ("steps 2 from river at dawn", "reconstructed", "bell", ""),
        ("steps 3 from river at dawn", "refused", "", "blocked"),
        ("steps 1 from bell at dawn", "refused", "", "blocked"),
        ("steps 2 from oak at frost", "missing", "", ""),
        ("steps 1 from oak at frost", "missing", "", ""),
        ("steps hot 3 from oak at dawn", "reconstructed", "lamp", "blocked"),
        ("steps hot 1 from oak at dawn", "qualified", "kettle; lamp", ""),
        ("steps 4 from kettle at dawn", "refused", "", "blocked"),
        ("steps 2 from lamp at market", "missing", "", ""),
        ("steps 3 from lamp at dawn", "refused", "", "blocked"),
    ];
    for (input, decision, surface, conflict) in hops {
        out.push(Case { kind: Kind::Hop, input, route: "structural", decision, surface, conflict, fields: "", keep: false });
    }
    let conflicted = [
        ("what is river at dawn", "refused", "", "temperature cold/hot"),
        ("steps hot 2 from oak at dawn", "refused", "", ""),
        ("steps 5 from oak at dawn", "refused", "", "blocked"),
        ("steps hot 4 from oak at dawn", "missing", "", "blocked"),
        ("steps hot 2 from lamp at dawn", "refused", "", "blocked"),
        ("what is river at storm", "missing", "", ""),
        ("steps hot 5 from oak at dawn", "refused", "", "blocked"),
        ("steps 2 from bell at dawn", "refused", "", "blocked"),
        ("steps 6 from oak at dawn", "refused", "", "blocked"),
        ("steps hot 2 from river at dawn", "missing", "", ""),
        ("what is kettle at market", "missing", "", ""),
        ("what is lamp at frost", "missing", "", ""),
        ("what is bell at storm", "missing", "", ""),
        ("what does oak blocks at dawn", "missing", "", ""),
        ("what does kettle holds at dawn", "missing", "", ""),
        ("what does kettle follows at dawn", "missing", "", ""),
        ("what does lamp follows at dawn", "missing", "", ""),
        ("steps 1 from oak at storm", "missing", "", ""),
        ("steps 2 from bell at frost", "missing", "", ""),
        ("what is river", "refused", "", "Dawn: temperature cold/hot."),
    ];
    for (input, decision, surface, conflict) in conflicted {
        out.push(Case { kind: Kind::Conflict, input, route: "structural", decision, surface, conflict, fields: "", keep: false });
    }
    let paraphrases = [
        ("during daylight the sky is blue", "sky|day|is|blue"),
        ("the sky looks blue while the day lasts", "sky|day|is|blue"),
        ("grass looks green during the day", "grass|day|is|green"),
        ("green covers the grass in daylight", "grass|day|is|green"),
        ("snow looks white during the day", "snow|day|is|white"),
        ("the daylight snow is white", "snow|day|is|white"),
        ("the sun looks yellow during the day", "sun|day|is|yellow"),
        ("daylight makes the sun yellow", "sun|day|is|yellow"),
        ("the sky looks dark at night", "sky|night|is|dark"),
        ("night makes the sky dark", "sky|night|is|dark"),
        ("an overcast sky looks gray", "sky|clouds|is|gray"),
        ("gray is the color of an overcast sky", "sky|clouds|is|gray"),
        ("snow is not green during daylight", "snow|day|is not|green"),
        ("daylight snow is not green", "snow|day|is not|green"),
        ("the day sky is not gray", "sky|day|is not|gray"),
        ("daylight sky is not gray", "sky|day|is not|gray"),
        ("grass is not blue during the day", "grass|day|is not|blue"),
        ("daylight grass is not blue", "grass|day|is not|blue"),
        ("the night sky appears dark", "sky|night|is|dark"),
        ("white is how snow looks by daylight", "snow|day|is|white"),
    ];
    for (input, fields) in paraphrases {
        out.push(Case { kind: Kind::Paraphrase, input, route: "neural", decision: "withheld", surface: "", conflict: "", fields, keep: true });
    }
    for input in [
        "where is the dragon",
        "who built the bridge",
        "add seven and nine",
        "translate this page",
        "book a train",
        "what time is lunch",
        "define recursion",
        "unlock the pod bay",
        "sing a lullaby",
        "price of tea",
        "left at the statue",
        "why is the well dry",
        "count the sheep",
        "name the capital",
        "draw a circle",
        "start the engine",
        "close the gate",
        "read the meter",
        "find the key",
        "call the harbor",
    ] {
        out.push(Case { kind: Kind::Unknown, input, route: "neural", decision: "withheld", surface: "", conflict: "", fields: "", keep: false });
    }
    out
}

fn spawn(exe: &Path, root: &Path, command: &str) -> Result<String> {
    let child = std::process::Command::new(exe).arg(command).current_dir(root).output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
    if !child.status.success() {
        anyhow::bail!("{command} failed: {text}");
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::{cases, check_structural, prepare, Kind};
    use crate::foundation::Session;
    use crate::gate::MaslowGate;

    #[test]
    fn one_hundred_routes_are_written_before_the_reader_opens() {
        let cases = cases();
        assert_eq!(cases.len(), 100);
        for kind in [Kind::Structural, Kind::Paraphrase, Kind::Hop, Kind::Conflict, Kind::Unknown] {
            assert_eq!(cases.iter().filter(|case| case.kind == kind).count(), 20);
        }
        let mut session = Session::blank();
        prepare(&mut session).unwrap();
        check_structural(&mut session, &cases).unwrap();
        for case in cases.iter().filter(|case| case.route == "neural") {
            assert!(session.ask(case.input).is_none(), "{}", case.input);
        }
        let tight = MaslowGate::new(1_000);
        assert!(tight.authorize_local_reader().is_err());
        assert_eq!(tight.active_language_parameters(), 0);
    }
}
