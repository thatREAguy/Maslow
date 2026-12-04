//! v0.10.45 association.
//! Two verified exposures can map an unfamiliar span onto an existing pattern.
//! One exposure cannot. The mapped fact is not stored.

use crate::acquire::find_checkpoint;
use crate::apply::{self, Fired};
use crate::compiler::LocalModel;
use crate::foundation::{BoundClaim, Session, LEADING_PARAMETERS, LEADING_READER};
use crate::gate::MaslowGate;
use anyhow::{bail, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

const AFTER: &str = "maslow_v0145_after.json";

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = find_checkpoint(dir) else {
        bail!("no local checkpoint");
    };
    let source = dir.join("examples").join("equate");
    if !source.join("score.txt").is_file() {
        bail!("the equate folder is missing");
    }
    let root = dir.join("maslow_v0145_equate");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&source, &root.join("equate"))?;
    let stored = root.join(checkpoint.file_name().unwrap());
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let exe = std::env::current_exe()?;
    println!("=== EQUATE v0.10.45 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    let read = spawn(&exe, &root, "equate-read")?;
    println!("{read}");
    if !read.contains("PASS: the equate read held.") || std::fs::read(&stored)? != before {
        bail!("equate read did not hold");
    }
    std::fs::remove_file(&stored)?;
    let reload = spawn(&exe, &root, "equate-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the equate reload held.") {
        bail!("equate reload opened the reader");
    }
    println!("PASS: the equate protocol held. An association is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = find_checkpoint(dir) else {
        bail!("no local checkpoint");
    };
    let folder = dir.join("equate");
    let original = std::fs::read(&path)?;
    let mut session = Session::blank();
    let mut reader = Reader::new(path.clone());
    let mut proposals = Vec::new();
    let inbox = files(&folder.join("inbox"))?;
    for file in &inbox {
        let bytes = std::fs::read(file)?;
        if verified(&session, &bytes) {
            continue;
        }
        let reading = reader.read(&sentence_of(&bytes)?)?;
        if preserve(&mut session, &reading)? {
            proposals.push((reading.entity, reading.context, reading.relation, reading.outcome));
        }
    }
    let first_reads = reader.reads;
    let inbox_lines: BTreeSet<String> = inbox.iter().map(|file| sentence_of(&std::fs::read(file).unwrap_or_default()).unwrap_or_default()).filter(|line| !line.is_empty()).collect();
    let mut admitted = BTreeMap::new();
    let mut duplicate = true;
    let mut induced = false;
    for file in files(&folder.join("evidence"))?.into_iter().chain(files(&folder.join("rules"))?) {
        let bytes = std::fs::read(&file)?;
        let relative = rel_key(&folder, &file);
        if let Some(capability) = apply::admit_document(&mut session, &bytes) {
            if apply::admit_document(&mut session, &bytes).is_some() {
                duplicate = false;
            }
            admitted.insert(relative.clone(), (bytes.clone(), capability));
        } else if std::str::from_utf8(&bytes).unwrap_or("").contains("induced") {
            induced = true;
        }
        if let Some(text) = crate::foundation::canonical_document(&bytes) {
            for line in text.lines() {
                if inbox_lines.contains(line) && apply::document_claims(line.as_bytes()).is_empty() {
                    let claim = BoundClaim { entity: line.to_string(), context: String::new(), relation: "unparsed".into(), outcome: "kept".into() };
                    if let Some(capability) = session.note_bound(&bytes, &[claim]) {
                        admitted.entry(relative.clone()).or_insert((bytes.clone(), capability));
                    }
                    let _ = session.note_alias(line, "", "unparsed", "kept", line);
                }
            }
        }
    }
    let mut marks = BTreeMap::new();
    for file in &inbox {
        let bytes = std::fs::read(file)?;
        let relative = rel_key(&folder, file);
        if verified(&session, &bytes) {
            let sentence = sentence_of(&bytes)?;
            let recalled = session.ask(&sentence).ok_or_else(|| anyhow::anyhow!("a retained sentence was not recalled"))?;
            if recalled.surface != sentence || recalled.weights_loaded {
                bail!("structural recall missed {sentence}");
            }
            marks.insert(relative, "closed");
        } else {
            let _ = reader.read(&sentence_of(&bytes)?)?;
            marks.insert(relative, "reopen");
        }
    }
    let second_reads = reader.reads - first_reads;
    let fired = apply::fire(&session)?;
    let before_links = show_links(&session);
    let before_projected = show_projected(&session);
    if !check_score(&folder.join("score.txt"), &mut session, &fired, &marks, &proposals)? || !duplicate || !induced || stored(&session, &fired) {
        bail!("the equate score did not hold");
    }
    for line in std::fs::read_to_string(folder.join("withdraw.txt"))?.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Some((bytes, capability)) = admitted.get(line) else {
            bail!("a withdrawal was not an admitted file");
        };
        if !session.withdraw(bytes, capability) {
            bail!("a withdrawal did not apply");
        }
    }
    let after = apply::fire(&session)?;
    session.save(&dir.join(AFTER))?;
    if !check_score(&folder.join("score-after.txt"), &mut session, &after, &BTreeMap::new(), &proposals)? || stored(&session, &after) {
        bail!("the withdrawn score did not hold");
    }
    reader.release();
    if reader.parameters != LEADING_PARAMETERS || reader.reads == 0 || std::fs::read(&path)? != original || reader.gate.active_language_parameters() != 0 {
        bail!("the checkpoint was not kept fixed");
    }
    let shown = proposals.iter().map(|(entity, context, relation, outcome)| format!("{entity}|{context}|{relation}|{outcome}")).collect::<Vec<_>>().join(" ");
    println!("first reads {first_reads}. second reads {second_reads}. neural forwards {}. parameters {LEADING_PARAMETERS}.", reader.forwards);
    println!("checkpoint unchanged true. duplicate documents rejected {duplicate}. induced document rejected {induced}.");
    println!("associations {before_links}.");
    println!("projected {before_projected}.");
    println!("fired {}", show(&fired));
    println!("after withdrawal associations {}.", show_links(&session));
    println!("after withdrawal projected {}.", show_projected(&session));
    println!("after withdrawal fired {}", show(&after));
    println!("proposals {shown}.");
    println!("derived lines stored false.");
    println!("PASS: the equate read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    if find_checkpoint(dir).is_some() {
        bail!("the checkpoint was still available at recall");
    }
    let mut session = Session::load(&dir.join(AFTER))?;
    let fired = apply::fire(&session)?;
    if !check_score(&dir.join("equate").join("score-after.txt"), &mut session, &fired, &BTreeMap::new(), &[])? || stored(&session, &fired) {
        bail!("restart did not keep the ledger");
    }
    println!("=== EQUATE RELOAD v0.10.45 ===");
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("verified and withdrawn state retained true. derived lines stored false. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the equate reload held.");
    Ok(())
}

struct Reader {
    path: PathBuf,
    gate: MaslowGate,
    model: Option<LocalModel>,
    reads: u64,
    forwards: u64,
    parameters: usize,
}

impl Reader {
    fn new(path: PathBuf) -> Self {
        Self { path, gate: MaslowGate::new(100_000), model: None, reads: 0, forwards: 0, parameters: 0 }
    }

    fn read(&mut self, sentence: &str) -> Result<crate::compiler::LocalReading> {
        if self.model.is_none() {
            self.gate.authorize_local_reader()?;
            self.gate.begin_reader(&self.path, LEADING_PARAMETERS)?;
            self.model = Some(LocalModel::open(&self.path)?);
            self.parameters = self.model.as_ref().unwrap().parameters();
        }
        self.gate.charge_reader_forward()?;
        self.gate.charge_reader_forward()?;
        let reading = self.model.as_ref().unwrap().read(sentence)?;
        self.reads += 1;
        self.forwards = reading.forwards;
        Ok(reading)
    }

    fn release(&mut self) {
        self.model = None;
        self.gate.release_language();
    }
}

fn preserve(session: &mut Session, reading: &crate::compiler::LocalReading) -> Result<bool> {
    if session.standing(&reading.entity, &reading.context, &reading.relation, &reading.outcome).is_some() {
        return Ok(false);
    }
    let kept = if reading.mapped { session.admit_neural(&reading.entity, &reading.context, &reading.relation, &reading.outcome) } else { false };
    let kept = if kept {
        true
    } else if session.standing(&reading.entity, &reading.context, &reading.relation, &reading.outcome).is_none() {
        session.admit_proposal(&reading.entity, &reading.context, &reading.relation, &reading.outcome, "neural")
    } else {
        false
    };
    if !kept {
        bail!("a proposal was not preserved");
    }
    let standing = session.standing(&reading.entity, &reading.context, &reading.relation, &reading.outcome).unwrap_or("absent");
    if standing == "consistent" || session.live_witnesses(&reading.entity, &reading.context, &reading.relation, &reading.outcome) != 0 {
        bail!("a proposal was treated as evidence");
    }
    Ok(true)
}

fn verified(session: &Session, bytes: &[u8]) -> bool {
    let parsed = apply::document_claims(bytes);
    if !parsed.is_empty() {
        return parsed.iter().all(|claim| session.standing(&claim.entity, &claim.context, &claim.relation, &claim.outcome) == Some("consistent"));
    }
    let Ok(sentence) = sentence_of(bytes) else { return false };
    session.standing(&sentence, "", "unparsed", "kept") == Some("consistent")
}

fn sentence_of(bytes: &[u8]) -> Result<String> {
    let Some(text) = crate::foundation::canonical_document(bytes) else { bail!("a file was empty") };
    Ok(text.lines().next().unwrap_or("").to_string())
}

fn check_score(path: &Path, session: &mut Session, fired: &[Fired], marks: &BTreeMap<String, &str>, proposals: &[(String, String, String, String)]) -> Result<bool> {
    let text = std::fs::read_to_string(path)?;
    let links = apply::associations(session);
    let projected = apply::projections(session);
    let mut seen = BTreeSet::new();
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.splitn(2, ' ');
        let kind = parts.next().unwrap_or("");
        let rest = parts.next().unwrap_or("").trim();
        let ok = match kind {
            "consistent" => standing_is(session, rest, "consistent"),
            "standing" => {
                let mut pair = rest.rsplitn(2, ' ');
                let want = pair.next().unwrap_or("");
                standing_is(session, pair.next().unwrap_or(""), want)
            }
            "live" => {
                let mut pair = rest.rsplitn(2, ' ');
                let count: usize = pair.next().unwrap_or("").parse().unwrap_or(usize::MAX);
                live_is(session, pair.next().unwrap_or(""), count)
            }
            "recall" => session.ask(rest).is_some_and(|step| step.surface == rest && !step.weights_loaded),
            "not-recalled" => session.ask(rest).map(|step| step.decision != "reconstructed" || step.surface != rest).unwrap_or(true),
            "support" => {
                let mut pair = rest.rsplitn(2, ' ');
                let count: usize = pair.next().unwrap_or("").parse().unwrap_or(usize::MAX);
                let key = pair.next().unwrap_or("");
                let mut names = key.split('|');
                let span = names.next().unwrap_or("");
                let relation = names.next().unwrap_or("");
                links.iter().any(|link| link.span == span && link.relation == relation && link.support == count)
            }
            "projected" => projected.iter().any(|item| format!("{}|{}|{}", item.entity, item.relation, item.outcome) == rest),
            "absent" => !projected.iter().any(|item| format!("{}|{}|{}", item.entity, item.relation, item.outcome) == rest),
            "fired" => fired_has(fired, rest, true),
            "missing" => fired_has(fired, rest, false),
            "not-stored" => !stored(session, fired),
            "proposals-unverified" => !proposals.is_empty() && proposals.iter().all(|(entity, context, relation, outcome)| {
                // A neural proposal is not evidence. A later conflicting proposal may mark the same key contradicted. Later evidence may make it consistent.
                let standing = session.standing(entity, context, relation, outcome).unwrap_or("");
                let live = session.live_witnesses(entity, context, relation, outcome);
                standing == "unverified" || standing == "contradicted" || (standing == "consistent" && live >= 2)
            }),
            "closed" | "reopen" => marks.get(rest).copied() == Some(kind),
            _ => false,
        };
        if !ok {
            bail!("{} missed: {line}", path.display());
        }
        if kind == "closed" || kind == "reopen" {
            seen.insert(rest.to_string());
        }
    }
    if !marks.is_empty() && seen.len() != marks.len() {
        return Ok(false);
    }
    Ok(true)
}

fn standing_is(session: &Session, key: &str, want: &str) -> bool {
    let Some((entity, context, relation, outcome)) = split_key(key) else { return false };
    session.standing(&entity, &context, &relation, &outcome) == Some(want)
}

fn live_is(session: &Session, key: &str, count: usize) -> bool {
    let Some((entity, context, relation, outcome)) = split_key(key) else { return false };
    session.live_witnesses(&entity, &context, &relation, &outcome) == count
}

fn split_key(key: &str) -> Option<(String, String, String, String)> {
    let parts: Vec<&str> = key.split('|').collect();
    if parts.len() != 4 { return None }
    Some((parts[0].into(), parts[1].into(), parts[2].into(), parts[3].into()))
}

fn fired_has(fired: &[Fired], rest: &str, present: bool) -> bool {
    let mut parts = rest.splitn(3, ' ');
    let rule = parts.next().unwrap_or("");
    let kind = parts.next().unwrap_or("");
    let line = parts.next().unwrap_or("");
    let Some(item) = fired.iter().find(|item| item.rule == rule) else { return !present };
    let has = match kind {
        "path" => item.paths.iter().any(|value| value == line),
        "then" => item.then_lines.iter().any(|value| value == line),
        _ => false,
    };
    has == present
}

fn stored(session: &Session, fired: &[Fired]) -> bool {
    let lines: Vec<&str> = fired.iter().flat_map(|item| item.paths.iter().chain(item.then_lines.iter())).map(String::as_str).collect();
    session.facts().iter().any(|fact| {
        let rendered = format!("{} {} {}", fact.0, fact.2, fact.3);
        lines.iter().any(|line| *line == rendered) || session.kept_evidence(&fact.0, &fact.1, &fact.2, &fact.3).iter().any(|item| lines.contains(&item.as_str()))
    })
}

fn show(fired: &[Fired]) -> String {
    if fired.is_empty() { return "none".into() }
    fired.iter().map(|item| format!("{} paths {:?} refused {:?} undetermined {:?}", item.rule, item.paths, item.refused, item.undetermined)).collect::<Vec<_>>().join("; ")
}

fn show_links(session: &Session) -> String {
    let links = apply::associations(session);
    if links.is_empty() { return "none".into() }
    links.iter().map(|link| format!("{}|{} {}", link.span, link.relation, link.support)).collect::<Vec<_>>().join(" ")
}

fn show_projected(session: &Session) -> String {
    let found = apply::projections(session);
    if found.is_empty() { return "none".into() }
    found.iter().map(|item| format!("{}|{}|{}", item.entity, item.relation, item.outcome)).collect::<Vec<_>>().join(" ")
}

fn rel_key(folder: &Path, file: &Path) -> String {
    file.strip_prefix(folder).unwrap_or(file).components().map(|component| component.as_os_str().to_string_lossy().into_owned()).collect::<Vec<_>>().join("/")
}

fn files(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut found = Vec::new();
    if dir.is_dir() {
        for entry in std::fs::read_dir(dir)? {
            let path = entry?.path();
            if path.extension().and_then(|ext| ext.to_str()) == Some("txt") {
                found.push(path);
            }
        }
    }
    found.sort();
    Ok(found)
}

fn copy_tree(from: &Path, to: &Path) -> Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        let target = to.join(entry.file_name());
        if entry.path().is_dir() { copy_tree(&entry.path(), &target)?; } else { std::fs::copy(entry.path(), target)?; }
    }
    Ok(())
}

fn spawn(exe: &Path, root: &Path, command: &str) -> Result<String> {
    let child = std::process::Command::new(exe).arg(command).current_dir(root).output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
    if !child.status.success() { bail!("{command} failed: {text}") }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::read;
    use crate::foundation::LEADING_PARAMETERS;
    use std::path::Path;

    #[test]
    fn two_exposures_transfer_and_one_exposure_does_not() {
        let root = std::env::temp_dir().join(format!("maslow_v0145_equate_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples").join("equate");
        super::copy_tree(&source, &root.join("equate")).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(crate::compiler::write_untrained_local(&checkpoint).unwrap(), LEADING_PARAMETERS);
        read(&root).unwrap();
        std::fs::remove_file(&checkpoint).unwrap();
        super::reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
