//! v0.10.35 generalized binding.
//! The rule is still supplied. The material names are not.
//! A path exists only when made-of, conducts, and connects each have two live witnesses.
//! The circuit is computed from that path. The reader is not opened.

use crate::foundation::{canonical_document, BoundClaim, Session, LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use std::path::Path;

const BEFORE: &str = "maslow_v0135_before.json";
const AFTER: &str = "maslow_v0135_after.json";

const COPPER: &[u8] = b"copper conducts electricity";
const COPPER_2: &[u8] = b"copper conducts electricity\nwitness";
const ALUMINUM: &[u8] = b"aluminum conducts electricity";
const ALUMINUM_2: &[u8] = b"aluminum conducts electricity\nwitness";
const SILVER: &[u8] = b"silver conducts electricity";
const SILVER_2: &[u8] = b"silver conducts electricity\nwitness";
const RUBBER: &[u8] = b"rubber does not conduct electricity";
const RUBBER_2: &[u8] = b"rubber does not conduct electricity\nwitness";
const MICA: &[u8] = b"mica conducts electricity";

const MADE_A: &[u8] = b"object-a is made of copper";
const MADE_A_2: &[u8] = b"object-a is made of copper\nwitness";
const MADE_B: &[u8] = b"object-b is made of aluminum";
const MADE_B_2: &[u8] = b"object-b is made of aluminum\nwitness";
const MADE_C: &[u8] = b"object-c is made of silver";
const MADE_C_2: &[u8] = b"object-c is made of silver\nwitness";
const MADE_D: &[u8] = b"object-d is made of rubber";
const MADE_D_2: &[u8] = b"object-d is made of rubber\nwitness";
const MADE_E: &[u8] = b"object-e is made of mica";
const MADE_E_2: &[u8] = b"object-e is made of mica\nwitness";

const LINK_A: &[u8] = b"object-a connects terminal-a1 and terminal-a2";
const LINK_A_2: &[u8] = b"object-a connects terminal-a1 and terminal-a2\nwitness";
const LINK_B: &[u8] = b"object-b connects terminal-b1 and terminal-b2";
const LINK_B_2: &[u8] = b"object-b connects terminal-b1 and terminal-b2\nwitness";
const LINK_C: &[u8] = b"object-c connects terminal-c1 and terminal-c2";
const LINK_C_2: &[u8] = b"object-c connects terminal-c1 and terminal-c2\nwitness";
const LINK_D: &[u8] = b"object-d connects terminal-d1 and terminal-d2";
const LINK_D_2: &[u8] = b"object-d connects terminal-d1 and terminal-d2\nwitness";
const LINK_E: &[u8] = b"object-e connects terminal-e1 and terminal-e2";
const LINK_E_2: &[u8] = b"object-e connects terminal-e1 and terminal-e2\nwitness";

const PATH_A: &str = "object-a provides a conductive path between terminal-a1 and terminal-a2";
const PATH_B: &str = "object-b provides a conductive path between terminal-b1 and terminal-b2";
const PATH_C: &str = "object-c provides a conductive path between terminal-c1 and terminal-c2";
const CIRCUIT_A: &str = "the circuit between terminal-a1 and terminal-a2 is closed";
const CIRCUIT_B: &str = "the circuit between terminal-b1 and terminal-b2 is closed";
const CIRCUIT_C: &str = "the circuit between terminal-c1 and terminal-c2 is closed";

struct Hit {
    object: String,
    left: String,
    right: String,
}

struct Found {
    paths: Vec<String>,
    circuits: Vec<String>,
    refused: Vec<String>,
    undetermined: Vec<String>,
}

struct Supports {
    copper: String,
    aluminum_link: String,
    silver_made: String,
}

pub fn run(dir: &Path) -> Result<()> {
    let root = dir.join("maslow_v0135_recombine");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let exe = std::env::current_exe()?;
    println!("=== RECOMBINE v0.10.35 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. This command does not open that reader.");
    let read = spawn(&exe, &root, "recombine-read")?;
    println!("{read}");
    if !read.contains("PASS: the recombine read held.") {
        bail!("recombine read did not hold");
    }
    let reload = spawn(&exe, &root, "recombine-reload")?;
    println!("{reload}");
    if !reload.contains("PASS: the recombine reload held.") || !reload.contains("Checkpoint loaded: false. Forwards 0.") {
        bail!("recombine reload did not hold");
    }
    println!("PASS: the recombine protocol held. A bound variable is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let mut session = Session::blank();
    if session.note_external(COPPER).is_some() || session.note_external(b"object-a provides a conductive path between terminal-a1 and terminal-a2").is_some() || session.record_count() != 0 {
        bail!("the grammar acquired a bound sentence");
    }
    let supports = drive(&mut session)?;
    let full = conclude(&session);
    if full.paths != vec![PATH_A.to_string(), PATH_B.to_string(), PATH_C.to_string()] || full.circuits != vec![CIRCUIT_A.to_string(), CIRCUIT_B.to_string(), CIRCUIT_C.to_string()] || full.refused != vec!["object-d".to_string()] || full.undetermined != vec!["object-e".to_string()] || stored(&session) {
        bail!("the five materials did not bind: paths {:?} refused {:?} open {:?}", full.paths, full.refused, full.undetermined);
    }
    session.save(&dir.join(BEFORE))?;
    if !session.withdraw(COPPER_2, &supports.copper) {
        bail!("the copper witness was not withdrawn");
    }
    let copper_standing = session.standing("copper", "", "conducts", "electricity").unwrap_or("absent");
    let after_copper = conclude(&session);
    if session.live_witnesses("copper", "", "conducts", "electricity") != 1 || after_copper.paths != vec![PATH_B.to_string(), PATH_C.to_string()] || after_copper.circuits != vec![CIRCUIT_B.to_string(), CIRCUIT_C.to_string()] || after_copper.refused != vec!["object-d".to_string()] || after_copper.undetermined != vec!["object-a".to_string(), "object-e".to_string()] || stored(&session) {
        bail!("copper withdrawal did not cascade: paths {:?} open {:?}", after_copper.paths, after_copper.undetermined);
    }
    let records = session.record_count();
    session.save(&dir.join(AFTER))?;
    let mut aluminum = Session::blank();
    let aluminum_supports = drive(&mut aluminum)?;
    if !aluminum.withdraw(LINK_B_2, &aluminum_supports.aluminum_link) {
        bail!("the aluminum link was not withdrawn");
    }
    let after_aluminum = conclude(&aluminum);
    if after_aluminum.paths != vec![PATH_A.to_string(), PATH_C.to_string()] || after_aluminum.circuits != vec![CIRCUIT_A.to_string(), CIRCUIT_C.to_string()] {
        bail!("aluminum withdrawal removed the wrong chain: {:?}", after_aluminum.paths);
    }
    let mut silver = Session::blank();
    let silver_supports = drive(&mut silver)?;
    if !silver.withdraw(MADE_C_2, &silver_supports.silver_made) {
        bail!("the silver composition was not withdrawn");
    }
    let after_silver = conclude(&silver);
    if after_silver.paths != vec![PATH_A.to_string(), PATH_B.to_string()] || after_silver.circuits != vec![CIRCUIT_A.to_string(), CIRCUIT_B.to_string()] {
        bail!("silver withdrawal removed the wrong chain: {:?}", after_silver.paths);
    }
    println!("parser acquired conducts false. duplicate document false. spaced copy false. copied withdrawal false.");
    println!("retained properties alone derived false.");
    println!("copper path true. aluminum path true. silver path true. rubber path false. mica undetermined.");
    println!("circuits 3. stored false. path witnesses 0.");
    println!("copper witness withdrawn. foundation standing {copper_standing}. live 1. copper path false. copper circuit false. copper undetermined. aluminum kept true. silver kept true.");
    println!("aluminum link withdrawn. aluminum path false. copper kept true. silver kept true.");
    println!("silver composition withdrawn. silver path false. copper kept true. aluminum kept true.");
    println!("records {records}. neural opens 0. forwards 0. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the recombine read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let before = Session::load(&dir.join(BEFORE))?;
    let after = Session::load(&dir.join(AFTER))?;
    let full = conclude(&before);
    let dropped = conclude(&after);
    if full.paths.len() != 3 || full.circuits.len() != 3 || full.refused != vec!["object-d".to_string()] || full.undetermined != vec!["object-e".to_string()] || stored(&before) || before.record_count() != 15 {
        bail!("reload did not recompute the three paths from the ledger");
    }
    if dropped.paths != vec![PATH_B.to_string(), PATH_C.to_string()] || dropped.circuits != vec![CIRCUIT_B.to_string(), CIRCUIT_C.to_string()] || dropped.undetermined != vec!["object-a".to_string(), "object-e".to_string()] || after.live_witnesses("copper", "", "conducts", "electricity") != 1 || stored(&after) {
        bail!("reload kept the copper path after one witness was withdrawn");
    }
    println!("=== RECOMBINE RELOAD v0.10.35 ===");
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("before withdrawal paths 3 circuits 3. after one copper witness paths 2 circuits 2. stored false. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the recombine reload held.");
    Ok(())
}

fn drive(session: &mut Session) -> Result<Supports> {
    let _ = note(session, COPPER)?;
    let copper = note(session, COPPER_2)?;
    let _ = note(session, ALUMINUM)?;
    let _ = note(session, ALUMINUM_2)?;
    if !conclude(session).paths.is_empty() || session.record_count() != 2 {
        bail!("retained properties formed a path");
    }
    if noted(session, COPPER).is_some() || noted(session, b"copper   conducts   electricity").is_some() || session.live_witnesses("copper", "", "conducts", "electricity") != 2 {
        bail!("a repeated document counted as a new witness");
    }
    if session.withdraw(COPPER_2, "copied-document") {
        bail!("a copied capability withdrew the copper claim");
    }
    let _ = note(session, MADE_A)?;
    let _ = note(session, MADE_A_2)?;
    let _ = note(session, LINK_A)?;
    let _ = note(session, LINK_A_2)?;
    if conclude(session).paths != vec![PATH_A.to_string()] || conclude(session).circuits != vec![CIRCUIT_A.to_string()] {
        bail!("retained copper did not recombine with the new object");
    }
    let _ = note(session, MADE_B)?;
    let _ = note(session, MADE_B_2)?;
    let _ = note(session, LINK_B)?;
    let aluminum_link = note(session, LINK_B_2)?;
    let _ = note(session, SILVER)?;
    let _ = note(session, SILVER_2)?;
    let _ = note(session, MADE_C)?;
    let silver_made = note(session, MADE_C_2)?;
    let _ = note(session, LINK_C)?;
    let _ = note(session, LINK_C_2)?;
    let _ = note(session, RUBBER)?;
    let _ = note(session, RUBBER_2)?;
    let _ = note(session, MADE_D)?;
    let _ = note(session, MADE_D_2)?;
    let _ = note(session, LINK_D)?;
    let _ = note(session, LINK_D_2)?;
    let _ = note(session, MICA)?;
    let _ = note(session, MADE_E)?;
    let _ = note(session, MADE_E_2)?;
    let _ = note(session, LINK_E)?;
    let _ = note(session, LINK_E_2)?;
    if session.live_witnesses("mica", "", "conducts", "electricity") != 1 || session.record_count() != 15 || stored(session) {
        bail!("the unverified material was treated as established");
    }
    if noted(session, b"object-a provides a conductive path between terminal-a1 and terminal-a2").is_some() {
        bail!("the derived path was admitted");
    }
    Ok(Supports { copper, aluminum_link, silver_made })
}

fn conclude(session: &Session) -> Found {
    let facts = session.facts();
    let mut hits = Vec::new();
    let mut refused = Vec::new();
    let mut undetermined = Vec::new();
    for (object, _, relation, material, _) in &facts {
        if relation != "made-of" || session.live_witnesses(object, "", "made-of", material) < 2 {
            continue;
        }
        for (entity, _, link, ends, _) in &facts {
            if entity != object || link != "connects" || session.live_witnesses(object, "", "connects", ends) < 2 {
                continue;
            }
            let Some((left, right)) = ends.split_once('/') else { continue };
            if left.is_empty() || right.is_empty() || left == right {
                continue;
            }
            let conducts = session.live_witnesses(material, "", "conducts", "electricity");
            let blocks = session.live_witnesses(material, "", "does-not-conduct", "electricity");
            if conducts >= 2 && blocks < 2 {
                hits.push(Hit { object: object.clone(), left: left.to_string(), right: right.to_string() });
            } else if blocks >= 2 && conducts < 2 {
                refused.push(object.clone());
            } else {
                undetermined.push(object.clone());
            }
        }
    }
    hits.sort_by(|one, other| one.object.cmp(&other.object).then(one.left.cmp(&other.left)).then(one.right.cmp(&other.right)));
    hits.dedup_by(|one, other| one.object == other.object && one.left == other.left && one.right == other.right);
    refused.sort();
    refused.dedup();
    undetermined.sort();
    undetermined.dedup();
    let paths: Vec<String> = hits.iter().map(path_line).collect();
    let circuits = circuits_of(&hits);
    Found { paths, circuits, refused, undetermined }
}

fn path_line(hit: &Hit) -> String {
    format!("{} provides a conductive path between {} and {}", hit.object, hit.left, hit.right)
}

fn circuits_of(hits: &[Hit]) -> Vec<String> {
    let mut lines: Vec<String> = hits.iter().map(|hit| format!("the circuit between {} and {} is closed", hit.left, hit.right)).collect();
    lines.sort();
    lines.dedup();
    lines
}

fn stored(session: &Session) -> bool {
    session.facts().iter().any(|fact| {
        fact.2 == "provides" || fact.2 == "closes" || session.kept_evidence(&fact.0, &fact.1, &fact.2, &fact.3).iter().any(|item| item.contains("conductive path") || item.contains("circuit"))
    })
}

fn note(session: &mut Session, bytes: &[u8]) -> Result<String> {
    noted(session, bytes).ok_or_else(|| anyhow::anyhow!("document was not new evidence"))
}

fn noted(session: &mut Session, bytes: &[u8]) -> Option<String> {
    session.note_bound(bytes, &claims_of(bytes))
}

fn claims_of(bytes: &[u8]) -> Vec<BoundClaim> {
    let Some(text) = canonical_document(bytes) else { return Vec::new() };
    text.lines().filter_map(claim_line).collect()
}

fn claim_line(line: &str) -> Option<BoundClaim> {
    let words: Vec<&str> = line.split_whitespace().collect();
    let claim = |entity: &str, relation: &str, outcome: &str| BoundClaim { entity: entity.to_string(), context: String::new(), relation: relation.to_string(), outcome: outcome.to_string() };
    match words.as_slice() {
        [object, "is", "made", "of", material] if token(object) && token(material) => Some(claim(object, "made-of", material)),
        [material, "conducts", "electricity"] if token(material) => Some(claim(material, "conducts", "electricity")),
        [material, "does", "not", "conduct", "electricity"] if token(material) => Some(claim(material, "does-not-conduct", "electricity")),
        [object, "connects", left, "and", right] if token(object) && token(left) && token(right) && left != right => Some(claim(object, "connects", &format!("{left}/{right}"))),
        _ => None,
    }
}

fn token(word: &str) -> bool {
    !word.is_empty() && word.chars().all(|ch| ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == '-')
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
    fn materials_bind_from_evidence_and_one_witness_removes_only_that_chain() {
        let root = std::env::temp_dir().join(format!("maslow_v0135_recombine_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        read(&root).unwrap();
        reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
