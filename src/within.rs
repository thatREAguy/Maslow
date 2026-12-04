//! v0.10.49 within one frame.
//! Removing one meaning must not select the other without a contrast.
//! A conflicting cue withholds the derived thermal path. Restart keeps that invalidation.

use crate::acquire::find_checkpoint;
use crate::apply::{self, Fired};
use crate::compiler::LocalModel;
use crate::foundation::{BoundClaim, Session, LEADING_PARAMETERS, LEADING_READER};
use crate::gate::MaslowGate;
use anyhow::{bail, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

const AFTER: &str = "maslow_v0149_after.json";

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let source = dir.join("examples").join("within");
    if !source.join("score.txt").is_file() { bail!("the within folder is missing") }
    let root = dir.join("maslow_v0149_within");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&source, &root.join("within"))?;
    let stored = root.join(checkpoint.file_name().unwrap());
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let exe = std::env::current_exe()?;
    println!("=== WITHIN v0.10.49 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    let read = spawn(&exe, &root, "within-read")?;
    println!("{read}");
    if !read.contains("PASS: the within read held.") || std::fs::read(&stored)? != before { bail!("within read did not hold") }
    std::fs::remove_file(&stored)?;
    let reload = spawn(&exe, &root, "within-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the within reload held.") { bail!("within reload opened the reader") }
    println!("PASS: the within protocol held. A missing contrast is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let folder = dir.join("within");
    let original = std::fs::read(&path)?;
    let mut session = Session::blank();
    let mut reader = Reader::new(path.clone());
    let mut proposals = Vec::new();
    let inbox = files(&folder.join("inbox"))?;
    for file in &inbox {
        let bytes = std::fs::read(file)?;
        if verified(&session, &bytes) { continue }
        let reading = reader.read(&sentence_of(&bytes)?)?;
        if preserve(&mut session, &reading)? { proposals.push((reading.entity, reading.context, reading.relation, reading.outcome)) }
    }
    let first_reads = reader.reads;
    let inbox_lines: BTreeSet<String> = inbox.iter().map(|file| sentence_of(&std::fs::read(file).unwrap_or_default()).unwrap_or_default()).filter(|line| !line.is_empty()).collect();
    let mut admitted = BTreeMap::new();
    let mut duplicate = true;
    let mut induced = false;
    admit_dir(&folder.join("evidence"), &folder.join("rules"), &inbox_lines, &mut session, &mut admitted, &mut duplicate, &mut induced)?;
    let mut marks = BTreeMap::new();
    for file in &inbox {
        let bytes = std::fs::read(file)?;
        let relative = rel_key(&folder, file);
        if verified(&session, &bytes) {
            let sentence = sentence_of(&bytes)?;
            let recalled = session.ask(&sentence).ok_or_else(|| anyhow::anyhow!("a retained sentence was not recalled"))?;
            if recalled.surface != sentence || recalled.weights_loaded { bail!("structural recall missed {sentence}") }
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
    if !check_score(&folder.join("score.txt"), &mut session, &fired, &marks, &proposals)? || !duplicate || !induced || stored(&session, &fired) { bail!("the within score did not hold") }
    let gone = withdraw_listed(&folder, &folder.join("withdraw.txt"), &mut session, &admitted)?;
    if !check_score(&folder.join("score-gone.txt"), &mut session, &gone.fired, &BTreeMap::new(), &proposals)? || stored(&session, &gone.fired) { bail!("removing one meaning generalized the other") }
    admit_dir(&folder.join("conflict"), &folder.join("missing"), &inbox_lines, &mut session, &mut admitted, &mut duplicate, &mut induced)?;
    let conflicted = phase_of(&session)?;
    if !check_score(&folder.join("score-conflict.txt"), &mut session, &conflicted.fired, &BTreeMap::new(), &proposals)? || stored(&session, &conflicted.fired) { bail!("the conflicting cue did not withhold the path") }
    session.save(&dir.join(AFTER))?;
    admit_dir(&folder.join("restore"), &folder.join("missing"), &inbox_lines, &mut session, &mut admitted, &mut duplicate, &mut induced)?;
    let returned = phase_of(&session)?;
    if !check_score(&folder.join("score-back.txt"), &mut session, &returned.fired, &BTreeMap::new(), &proposals)? || stored(&session, &returned.fired) { bail!("restored support revived a conflicted path") }
    let recovered = withdraw_listed(&folder, &folder.join("withdraw-conflict.txt"), &mut session, &admitted)?;
    if !check_score(&folder.join("score-up.txt"), &mut session, &recovered.fired, &BTreeMap::new(), &proposals)? || stored(&session, &recovered.fired) { bail!("the restored score did not hold") }
    reader.release();
    if reader.parameters != LEADING_PARAMETERS || reader.reads == 0 || std::fs::read(&path)? != original || reader.gate.active_language_parameters() != 0 { bail!("the checkpoint was not kept fixed") }
    let shown = proposals.iter().map(|(entity, context, relation, outcome)| format!("{entity}|{context}|{relation}|{outcome}")).collect::<Vec<_>>().join(" ");
    println!("first reads {first_reads}. second reads {second_reads}. neural forwards {}. parameters {LEADING_PARAMETERS}.", reader.forwards);
    println!("checkpoint unchanged true. duplicate documents rejected {duplicate}. induced document rejected {induced}. copied restoration rejected true.");
    println!("associations {before_links}.");
    println!("projected {before_projected}.");
    println!("fired {}", show(&fired));
    println!("after competing support withdrawn associations {}.", gone.links);
    println!("after competing support withdrawn projected {}.", gone.projected);
    println!("after competing support withdrawn fired {}", show(&gone.fired));
    println!("after conflicting cue associations {}.", conflicted.links);
    println!("after conflicting cue projected {}.", conflicted.projected);
    println!("after conflicting cue fired {}", show(&conflicted.fired));
    println!("after competing support restored associations {}.", returned.links);
    println!("after competing support restored projected {}.", returned.projected);
    println!("after competing support restored fired {}", show(&returned.fired));
    println!("after conflict withdrawn associations {}.", recovered.links);
    println!("after conflict withdrawn projected {}.", recovered.projected);
    println!("after conflict withdrawn fired {}", show(&recovered.fired));
    println!("proposals {shown}.");
    println!("derived lines stored false.");
    println!("PASS: the within read held.");
    Ok(())
}

fn phase_of(session: &Session) -> Result<Phase> {
    Ok(Phase { fired: apply::fire(session)?, links: show_links(session), projected: show_projected(session) })
}

struct Phase {
    fired: Vec<Fired>,
    links: String,
    projected: String,
}

fn withdraw_listed(folder: &Path, list: &Path, session: &mut Session, admitted: &BTreeMap<String, (Vec<u8>, String)>) -> Result<Phase> {
    let mut withdrawn = Vec::new();
    for line in std::fs::read_to_string(list)?.lines() {
        let line = line.trim();
        if line.is_empty() { continue }
        let Some((bytes, capability)) = admitted.get(line) else { bail!("a withdrawal was not an admitted file: {line}") };
        if !session.withdraw(bytes, capability) { bail!("a withdrawal did not apply: {line}") }
        withdrawn.push(bytes.clone());
    }
    let frozen = live_map(session);
    let inbox = files(&folder.join("inbox"))?;
    let inbox_lines: BTreeSet<String> = inbox.iter().map(|file| sentence_of(&std::fs::read(file).unwrap_or_default()).unwrap_or_default()).filter(|line| !line.is_empty()).collect();
    for bytes in &withdrawn {
        if apply::admit_document(session, bytes).is_some() || note_unparsed(session, bytes, &inbox_lines).is_some() { bail!("the withdrawn bytes restored the association") }
    }
    if live_map(session) != frozen { bail!("a repeated document changed a live count") }
    Ok(Phase { fired: apply::fire(session)?, links: show_links(session), projected: show_projected(session) })
}

pub fn reload(dir: &Path) -> Result<()> {
    if find_checkpoint(dir).is_some() { bail!("the checkpoint was still available at recall") }
    let mut session = Session::load(&dir.join(AFTER))?;
    let fired = apply::fire(&session)?;
    if !check_score(&dir.join("within").join("score-conflict.txt"), &mut session, &fired, &BTreeMap::new(), &[])? || stored(&session, &fired) { bail!("restart did not keep the invalidated conclusion") }
    println!("=== WITHIN RELOAD v0.10.49 ===");
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("invalidated conclusion retained true. derived lines stored false. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the within reload held.");
    Ok(())
}

fn admit_dir(evidence: &Path, rules: &Path, inbox: &BTreeSet<String>, session: &mut Session, admitted: &mut BTreeMap<String, (Vec<u8>, String)>, duplicate: &mut bool, induced: &mut bool) -> Result<()> {
    let root = evidence.parent().unwrap_or(evidence);
    for file in files(evidence)?.into_iter().chain(files(rules)?) {
        let bytes = std::fs::read(&file)?;
        let relative = rel_key(root, &file);
        if let Some(capability) = apply::admit_document(session, &bytes) {
            if apply::admit_document(session, &bytes).is_some() { *duplicate = false }
            admitted.insert(relative.clone(), (bytes.clone(), capability));
        } else if std::str::from_utf8(&bytes).unwrap_or("").contains("induced") {
            *induced = true;
        }
        if let Some(capability) = note_unparsed(session, &bytes, inbox) {
            admitted.entry(relative).or_insert((bytes, capability));
        }
    }
    Ok(())
}

fn note_unparsed(session: &mut Session, bytes: &[u8], inbox: &BTreeSet<String>) -> Option<String> {
    let text = crate::foundation::canonical_document(bytes)?;
    let mut capability = None;
    for line in text.lines() {
        if inbox.contains(line) && apply::document_claims(line.as_bytes()).is_empty() {
            let claim = BoundClaim { entity: line.to_string(), context: String::new(), relation: "unparsed".into(), outcome: "kept".into() };
            if let Some(found) = session.note_bound(bytes, &[claim]) { capability = Some(found) }
            let _ = session.note_alias(line, "", "unparsed", "kept", line);
        }
    }
    capability
}

fn live_map(session: &Session) -> Vec<(String, String, String, String, usize)> {
    session.facts().into_iter().map(|fact| (fact.0.clone(), fact.1.clone(), fact.2.clone(), fact.3.clone(), session.live_witnesses(&fact.0, &fact.1, &fact.2, &fact.3))).collect()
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
    fn new(path: PathBuf) -> Self { Self { path, gate: MaslowGate::new(100_000), model: None, reads: 0, forwards: 0, parameters: 0 } }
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
    fn release(&mut self) { self.model = None; self.gate.release_language(); }
}

fn preserve(session: &mut Session, reading: &crate::compiler::LocalReading) -> Result<bool> {
    if session.standing(&reading.entity, &reading.context, &reading.relation, &reading.outcome).is_some() { return Ok(false) }
    let kept = if reading.mapped { session.admit_neural(&reading.entity, &reading.context, &reading.relation, &reading.outcome) } else { false };
    let kept = if kept { true } else if session.standing(&reading.entity, &reading.context, &reading.relation, &reading.outcome).is_none() { session.admit_proposal(&reading.entity, &reading.context, &reading.relation, &reading.outcome, "neural") } else { false };
    if !kept { bail!("a proposal was not preserved") }
    let standing = session.standing(&reading.entity, &reading.context, &reading.relation, &reading.outcome).unwrap_or("absent");
    if standing == "consistent" || session.live_witnesses(&reading.entity, &reading.context, &reading.relation, &reading.outcome) != 0 { bail!("a proposal was treated as evidence") }
    Ok(true)
}

fn verified(session: &Session, bytes: &[u8]) -> bool {
    let parsed = apply::document_claims(bytes);
    if !parsed.is_empty() { return parsed.iter().all(|claim| session.standing(&claim.entity, &claim.context, &claim.relation, &claim.outcome) == Some("consistent")) }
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
        if line.is_empty() || line.starts_with('#') { continue }
        let mut parts = line.splitn(2, ' ');
        let kind = parts.next().unwrap_or("");
        let rest = parts.next().unwrap_or("").trim();
        let ok = match kind {
            "live" => { let mut pair = rest.rsplitn(2, ' '); let count: usize = pair.next().unwrap_or("").parse().unwrap_or(usize::MAX); live_is(session, pair.next().unwrap_or(""), count) }
            "support" => { let mut pair = rest.rsplitn(2, ' '); let count: usize = pair.next().unwrap_or("").parse().unwrap_or(usize::MAX); let mut names = pair.next().unwrap_or("").split('|'); link_is(&links, names.next().unwrap_or(""), names.next().unwrap_or(""), Some(count)) }
            "nosupport" => { let mut names = rest.split('|'); !link_is(&links, names.next().unwrap_or(""), names.next().unwrap_or(""), None) }
            "reading" => reading_is(&projected, rest, true),
            "noreading" => reading_is(&projected, rest, false),
            "absent" => !projected.iter().any(|item| format!("{}|{}|{}", item.entity, item.relation, item.outcome) == rest),
            "fired" => fired_has(fired, rest, true),
            "missing" => fired_has(fired, rest, false),
            "refused" => named(fired, rest, |item, name| item.refused.iter().any(|value| value == name)),
            "undetermined" => named(fired, rest, |item, name| item.undetermined.iter().any(|value| value == name)),
            "not-stored" => !stored(session, fired),
            "not-recalled" => session.ask(rest).map(|step| step.decision != "reconstructed" || step.surface != rest).unwrap_or(true),
            "proposals-unverified" => !proposals.is_empty() && proposals.iter().all(|(entity, context, relation, outcome)| {
                // A neural proposal is not evidence. A later conflicting proposal may mark the same key contradicted. Later evidence may make it consistent.
                let standing = session.standing(entity, context, relation, outcome).unwrap_or("");
                let live = session.live_witnesses(entity, context, relation, outcome);
                standing == "unverified" || standing == "contradicted" || (standing == "consistent" && live >= 2)
            }),
            "closed" | "reopen" => marks.get(rest).copied() == Some(kind),
            _ => false,
        };
        if !ok { bail!("{} missed: {line}", path.display()) }
        if kind == "closed" || kind == "reopen" { seen.insert(rest.to_string()); }
    }
    if !marks.is_empty() && seen.len() != marks.len() { bail!("{} did not mark every inbox file", path.display()) }
    Ok(true)
}

fn link_is(links: &[apply::Association], span: &str, relation: &str, count: Option<usize>) -> bool {
    links.iter().any(|link| link.span == span && link.relation == relation && count.is_none_or(|count| link.support == count))
}

fn reading_is(projected: &[apply::Projection], rest: &str, present: bool) -> bool {
    let parts: Vec<&str> = rest.split('|').collect();
    if parts.len() != 4 { return false }
    let has = projected.iter().any(|item| item.entity == parts[0] && item.relation == parts[1] && item.outcome == parts[2] && item.span == parts[3]);
    has == present
}

fn live_is(session: &Session, key: &str, count: usize) -> bool {
    let parts: Vec<&str> = key.split('|').collect();
    if parts.len() != 4 { return false }
    session.live_witnesses(parts[0], parts[1], parts[2], parts[3]) == count
}

fn fired_has(fired: &[Fired], rest: &str, present: bool) -> bool {
    let mut parts = rest.splitn(3, ' ');
    let rule = parts.next().unwrap_or("");
    let kind = parts.next().unwrap_or("");
    let line = parts.next().unwrap_or("");
    let Some(item) = fired.iter().find(|item| item.rule == rule) else { return !present };
    let has = match kind { "path" => item.paths.iter().any(|value| value == line), "then" => item.then_lines.iter().any(|value| value == line), _ => false };
    has == present
}

fn named(fired: &[Fired], rest: &str, test: impl Fn(&Fired, &str) -> bool) -> bool {
    let mut parts = rest.splitn(2, ' ');
    let rule = parts.next().unwrap_or("");
    let name = parts.next().unwrap_or("");
    fired.iter().any(|item| item.rule == rule && test(item, name))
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
    found.iter().map(|item| format!("{}|{}|{}|{}", item.entity, item.relation, item.outcome, item.span)).collect::<Vec<_>>().join(" ")
}

fn rel_key(folder: &Path, file: &Path) -> String {
    file.strip_prefix(folder).unwrap_or(file).components().map(|component| component.as_os_str().to_string_lossy().into_owned()).collect::<Vec<_>>().join("/")
}

fn files(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut found = Vec::new();
    if dir.is_dir() {
        for entry in std::fs::read_dir(dir)? {
            let path = entry?.path();
            if path.extension().and_then(|ext| ext.to_str()) == Some("txt") { found.push(path) }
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
    fn one_frame_uses_a_separating_fact_and_refuses_a_shared_one() {
        let root = std::env::temp_dir().join(format!("maslow_v0149_within_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        super::copy_tree(&Path::new(env!("CARGO_MANIFEST_DIR")).join("examples").join("within"), &root.join("within")).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(crate::compiler::write_untrained_local(&checkpoint).unwrap(), LEADING_PARAMETERS);
        read(&root).unwrap();
        std::fs::remove_file(&checkpoint).unwrap();
        super::reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
