//! v0.10.34 three-domain synthesis.
//! Composition, electrical property, and connectivity are separate claims.
//! A supplied rule may use the derived path. The path is not stored as evidence.
//! The foundation parser does not acquire these sentences. The reader is not opened.

use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

const BEFORE: &str = "maslow_v0134_before.json";
const AFTER: &str = "maslow_v0134_after.json";
const COMPOSITION: &str = "object-a is made of copper";
const PROPERTY: &str = "copper conducts electricity";
const CONNECTIVITY: &str = "object-a connects terminal-x and terminal-y";
const RUBBER: &str = "object-b is made of rubber";
const RUBBER_LINK: &str = "object-b connects terminal-p and terminal-q";
const PATH: &str = "object-a provides a conductive path between terminal-x and terminal-y";
const CIRCUIT: &str = "the circuit between terminal-x and terminal-y is closed";

#[derive(Clone, Serialize, Deserialize)]
struct Ledger {
    next: usize,
    claims: Vec<Claim>,
}

#[derive(Clone, Serialize, Deserialize)]
struct Claim {
    sentence: String,
    sources: Vec<String>,
    retractions: Vec<String>,
}

struct Supports {
    composition: String,
    property: String,
    connectivity: String,
}

pub fn run(dir: &Path) -> Result<()> {
    let root = dir.join("maslow_v0134_domains");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let exe = std::env::current_exe()?;
    println!("=== DOMAINS v0.10.34 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. This command does not open that reader.");
    let read = spawn(&exe, &root, "domains-read")?;
    println!("{read}");
    if !read.contains("PASS: the domains read held.") {
        bail!("domains read did not hold");
    }
    let reload = spawn(&exe, &root, "domains-reload")?;
    println!("{reload}");
    if !reload.contains("PASS: the domains reload held.") || !reload.contains("Checkpoint loaded: false. Forwards 0.") {
        bail!("domains reload did not hold");
    }
    println!("PASS: the domains protocol held. A derived path is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let mut foundation = Session::blank();
    for sentence in [COMPOSITION, PROPERTY, CONNECTIVITY, PATH, CIRCUIT] {
        if foundation.note_external(sentence.as_bytes()).is_some() || foundation.record_count() != 0 {
            bail!("the foundation parser acquired {sentence}");
        }
    }
    let mut ledger = Ledger::blank();
    let supports = drive(&mut ledger)?;
    ledger.save(&dir.join(BEFORE))?;
    if !ledger.withdraw(&supports.composition) {
        bail!("the composition witness was not withdrawn");
    }
    if path_of(&ledger).is_some() || circuit_of(&ledger).is_some() || live(&ledger, COMPOSITION) != 1 || standing(&ledger, COMPOSITION) != "unverified" || live(&ledger, PROPERTY) != 2 || live(&ledger, CONNECTIVITY) != 2 || stored(&ledger) {
        bail!("withdrawing composition left a dependent conclusion");
    }
    let records = ledger.claims.len();
    ledger.save(&dir.join(AFTER))?;
    let mut property = Ledger::blank();
    let property_supports = drive(&mut property)?;
    if !property.withdraw(&property_supports.property) || path_of(&property).is_some() || circuit_of(&property).is_some() || live(&property, PROPERTY) != 1 || standing(&property, PROPERTY) != "unverified" || live(&property, COMPOSITION) != 2 || live(&property, CONNECTIVITY) != 2 {
        bail!("withdrawing the property left a dependent conclusion");
    }
    let mut link = Ledger::blank();
    let link_supports = drive(&mut link)?;
    if !link.withdraw(&link_supports.connectivity) || path_of(&link).is_some() || circuit_of(&link).is_some() || live(&link, CONNECTIVITY) != 1 || standing(&link, CONNECTIVITY) != "unverified" || live(&link, COMPOSITION) != 2 || live(&link, PROPERTY) != 2 {
        bail!("withdrawing connectivity left a dependent conclusion");
    }
    println!("parser acquired the three domain sentences false. derived sentence admitted false.");
    println!("two domains derived false. one connectivity witness derived false. live 1.");
    println!("derived {PATH}. stored false. path witnesses 0.");
    println!("subsequent {CIRCUIT}. used the derived path true. stored false.");
    println!("rubber path false.");
    println!("composition witness withdrawn. standing unverified. live 1. path false. circuit false. property kept true. connectivity kept true.");
    println!("property witness withdrawn. standing unverified. live 1. path false. circuit false. composition kept true. connectivity kept true.");
    println!("connectivity witness withdrawn. standing unverified. live 1. path false. circuit false. composition kept true. property kept true.");
    println!("records {records}. neural opens 0. forwards 0. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the domains read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let before = Ledger::load(&dir.join(BEFORE))?;
    let after = Ledger::load(&dir.join(AFTER))?;
    if path_of(&before).as_deref() != Some(PATH) || circuit_of(&before).as_deref() != Some(CIRCUIT) || stored(&before) || before.claims.len() != 5 {
        bail!("reload stored the derived path or did not recompute it");
    }
    if path_of(&after).is_some() || circuit_of(&after).is_some() || live(&after, COMPOSITION) != 1 || standing(&after, COMPOSITION) != "unverified" || live(&after, PROPERTY) != 2 || live(&after, CONNECTIVITY) != 2 || stored(&after) {
        bail!("reload kept a dependent conclusion after composition lost a witness");
    }
    println!("=== DOMAINS RELOAD v0.10.34 ===");
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("before withdrawal path true circuit true. after one composition witness path false circuit false. stored false. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the domains reload held.");
    Ok(())
}

fn drive(ledger: &mut Ledger) -> Result<Supports> {
    let _ = admit(ledger, COMPOSITION)?;
    let composition = admit(ledger, COMPOSITION)?;
    let _ = admit(ledger, PROPERTY)?;
    let property = admit(ledger, PROPERTY)?;
    if path_of(ledger).is_some() || circuit_of(ledger).is_some() {
        bail!("two domains formed the path");
    }
    let _ = admit(ledger, CONNECTIVITY)?;
    if path_of(ledger).is_some() || live(ledger, CONNECTIVITY) != 1 {
        bail!("one connectivity witness formed the path");
    }
    let connectivity = admit(ledger, CONNECTIVITY)?;
    if path_of(ledger).as_deref() != Some(PATH) || circuit_of(ledger).as_deref() != Some(CIRCUIT) || stored(ledger) {
        bail!("the three domains did not form an unstored path and circuit");
    }
    if admit(ledger, PATH).is_ok() || admit(ledger, CIRCUIT).is_ok() {
        bail!("the derived sentences were admitted as evidence");
    }
    let _ = admit(ledger, RUBBER)?;
    let _ = admit(ledger, RUBBER)?;
    let _ = admit(ledger, RUBBER_LINK)?;
    let _ = admit(ledger, RUBBER_LINK)?;
    if path_of(ledger).as_deref() != Some(PATH) || ledger.claims.len() != 5 || stored(ledger) {
        bail!("rubber formed a conductive path");
    }
    Ok(Supports { composition, property, connectivity })
}

fn path_of(ledger: &Ledger) -> Option<&'static str> {
    if ready(ledger, COMPOSITION) && ready(ledger, PROPERTY) && ready(ledger, CONNECTIVITY) { Some(PATH) } else { None }
}

fn circuit_of(ledger: &Ledger) -> Option<&'static str> {
    path_of(ledger).map(|_| CIRCUIT)
}

fn ready(ledger: &Ledger, sentence: &str) -> bool {
    ledger.claims.iter().any(|claim| claim.sentence == sentence && live_claim(claim) >= 2 && standing_claim(claim) == "consistent")
}

fn live(ledger: &Ledger, sentence: &str) -> usize {
    ledger.claims.iter().find(|claim| claim.sentence == sentence).map(live_claim).unwrap_or(0)
}

fn standing(ledger: &Ledger, sentence: &str) -> &'static str {
    ledger.claims.iter().find(|claim| claim.sentence == sentence).map(standing_claim).unwrap_or("absent")
}

fn stored(ledger: &Ledger) -> bool {
    ledger.claims.iter().any(|claim| claim.sentence == PATH || claim.sentence == CIRCUIT)
}

fn live_claim(claim: &Claim) -> usize {
    claim.sources.iter().filter(|source| !claim.retractions.contains(source)).count()
}

fn standing_claim(claim: &Claim) -> &'static str {
    if !claim.sources.is_empty() && claim.sources.iter().all(|source| claim.retractions.contains(source)) {
        "retracted"
    } else if live_claim(claim) >= 2 {
        "consistent"
    } else {
        "unverified"
    }
}

fn admit(ledger: &mut Ledger, sentence: &str) -> Result<String> {
    if !matches!(sentence, COMPOSITION | PROPERTY | CONNECTIVITY | RUBBER | RUBBER_LINK) {
        bail!("not a domain sentence");
    }
    let source = format!("w{}", ledger.next);
    ledger.next += 1;
    if let Some(claim) = ledger.claims.iter_mut().find(|claim| claim.sentence == sentence) {
        if claim.sources.contains(&source) {
            bail!("same source");
        }
        claim.sources.push(source.clone());
    } else {
        ledger.claims.push(Claim { sentence: sentence.to_string(), sources: vec![source.clone()], retractions: Vec::new() });
    }
    Ok(source)
}

impl Ledger {
    fn blank() -> Self {
        Self { next: 0, claims: Vec::new() }
    }

    fn withdraw(&mut self, source: &str) -> bool {
        let mut changed = false;
        for claim in &mut self.claims {
            if claim.sources.iter().any(|found| found == source) && !claim.retractions.iter().any(|found| found == source) {
                claim.retractions.push(source.to_string());
                changed = true;
            }
        }
        changed
    }

    fn save(&self, path: &Path) -> Result<()> {
        std::fs::write(path, serde_json::to_string_pretty(self)?)?;
        Ok(())
    }

    fn load(path: &Path) -> Result<Self> {
        Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?)
    }
}

fn spawn(exe: &Path, root: &Path, command: &str) -> Result<String> {
    let child = std::process::Command::new(exe).arg(command).current_dir(root).output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
    if !child.status.success() {
        bail!("{command} failed: {text}");
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::{read, reload};

    #[test]
    fn three_domains_derive_an_unstored_path_and_one_witness_removes_the_circuit() {
        let root = std::env::temp_dir().join(format!("maslow_v0134_domains_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        read(&root).unwrap();
        reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
