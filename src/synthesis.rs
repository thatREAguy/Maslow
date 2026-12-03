//! v0.10.32 cross-domain synthesis.
//! An old custody fact and a new temperature fact can form one sentence.
//! That sentence is not stored. One withdrawn witness removes it.
//! The reader is not opened.

use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use std::path::Path;

const BEFORE: &str = "maslow_v0132_before.json";
const AFTER: &str = "maslow_v0132_after.json";
const CONCLUSION: &str = "oak holds a hot lamp at dawn";

const LAMP_HOLD: &[u8] = b"oak holds lamp at dawn";
const LAMP_HOLD_2: &[u8] = b"oak holds lamp at dawn\ncustody witness";
const BELL_HOLD: &[u8] = b"oak holds bell at dawn";
const BELL_HOLD_2: &[u8] = b"oak holds bell at dawn\ncustody witness";
const LAMP_HOT: &[u8] = b"lamp is hot at dawn";
const LAMP_HOT_2: &[u8] = b"lamp is hot at dawn\ntemperature witness";
const LAMP_FROST: &[u8] = b"lamp is hot at frost";
const LAMP_FROST_2: &[u8] = b"lamp is hot at frost\ntemperature witness";
const BELL_OPEN: &[u8] = b"bell is open at dawn";
const BELL_OPEN_2: &[u8] = b"bell is open at dawn\nopenness witness";

struct Supports {
    custody_first: String,
    custody_second: String,
    temperature_first: String,
    temperature_second: String,
}

pub fn run(dir: &Path) -> Result<()> {
    let root = dir.join("maslow_v0132_synthesis");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let exe = std::env::current_exe()?;
    println!("=== SYNTHESIS v0.10.32 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. This command does not open that reader.");
    let read = spawn(&exe, &root, "synthesis-read")?;
    println!("{read}");
    if !read.contains("PASS: the synthesis read held.") {
        bail!("synthesis read did not hold");
    }
    let reload = spawn(&exe, &root, "synthesis-reload")?;
    println!("{reload}");
    if !reload.contains("PASS: the synthesis reload held.") || !reload.contains("Checkpoint loaded: false. Forwards 0.") {
        bail!("synthesis reload did not hold");
    }
    println!("PASS: the synthesis protocol held. A derived sentence is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let mut session = Session::blank();
    let supports = drive(&mut session)?;
    session.save(&dir.join(BEFORE))?;
    if !session.withdraw(LAMP_HOT_2, &supports.temperature_second) {
        bail!("the second temperature witness was not withdrawn");
    }
    let one_left = derived(&session) == vec![CONCLUSION.to_string()] && session.standing("lamp", "dawn", "is", "hot") == Some("consistent");
    if !one_left {
        bail!(
            "one remaining witness changed the conclusion: derived {:?} standing {:?}",
            derived(&session),
            session.standing("lamp", "dawn", "is", "hot")
        );
    }
    if !session.withdraw(LAMP_HOT, &supports.temperature_first) {
        bail!("the first temperature witness was not withdrawn");
    }
    let dropped = derived(&session).is_empty();
    let custody_kept = session.standing("oak", "dawn", "holds", "lamp") == Some("consistent");
    let temperature_retracted = session.standing("lamp", "dawn", "is", "hot") == Some("retracted");
    let records = session.record_count();
    if !dropped || !custody_kept || !temperature_retracted || records != 5 || stored(&session) {
        bail!(
            "withdrawing the temperature support did not drop only the conclusion: derived {:?} custody {custody_kept} temperature {:?} records {records} stored {}",
            derived(&session),
            session.standing("lamp", "dawn", "is", "hot"),
            stored(&session)
        );
    }
    session.save(&dir.join(AFTER))?;
    let mut other = Session::blank();
    let other_supports = drive(&mut other)?;
    if !other.withdraw(LAMP_HOLD_2, &other_supports.custody_second) || !other.withdraw(LAMP_HOLD, &other_supports.custody_first) {
        bail!("the custody support was not withdrawn");
    }
    let custody_dropped = derived(&other).is_empty();
    let temperature_kept = other.standing("lamp", "dawn", "is", "hot") == Some("consistent");
    let custody_retracted = other.standing("oak", "dawn", "holds", "lamp") == Some("retracted");
    if !custody_dropped || !temperature_kept || !custody_retracted || other.record_count() != 5 || stored(&other) {
        bail!(
            "withdrawing the custody support did not drop only the conclusion: derived {:?} temperature {temperature_kept} custody {:?} stored {}",
            derived(&other),
            other.standing("oak", "dawn", "holds", "lamp"),
            stored(&other)
        );
    }
    println!("old custody consistent true. before new domain derived false.");
    println!("one witness derived false.");
    println!("derived {CONCLUSION}. stored false.");
    println!("openness crossed false. other context crossed false. holder became hot false.");
    println!("one temperature witness withdrawn. derived still true. temperature standing consistent.");
    println!("temperature support withdrawn. derived false. custody kept true. temperature retracted true.");
    println!("custody support withdrawn. derived false. temperature kept true. custody retracted true.");
    println!("records {records}. neural opens 0. forwards 0. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the synthesis read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let before = Session::load(&dir.join(BEFORE))?;
    let after = Session::load(&dir.join(AFTER))?;
    if derived(&before) != vec![CONCLUSION.to_string()] || stored(&before) || before.record_count() != 5 {
        bail!("reload derived a stored sentence, or did not derive the join");
    }
    if !derived(&after).is_empty()
        || after.standing("lamp", "dawn", "is", "hot") != Some("retracted")
        || after.standing("oak", "dawn", "holds", "lamp") != Some("consistent")
        || after.standing("oak", "dawn", "is", "hot").is_some()
        || after.record_count() != 5
        || stored(&after)
    {
        bail!("reload kept the conclusion after the witness was withdrawn");
    }
    println!("=== SYNTHESIS RELOAD v0.10.32 ===");
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("before withdrawal derived true. after withdrawal derived false.");
    println!("stored false. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the synthesis reload held.");
    Ok(())
}

fn drive(session: &mut Session) -> Result<Supports> {
    let custody_first = admit(session, LAMP_HOLD)?;
    let custody_second = admit(session, LAMP_HOLD_2)?;
    let _ = admit(session, BELL_HOLD)?;
    let _ = admit(session, BELL_HOLD_2)?;
    if session.record_count() != 2
        || session.standing("oak", "dawn", "holds", "lamp") != Some("consistent")
        || session.standing("oak", "dawn", "holds", "bell") != Some("consistent")
        || !derived(session).is_empty()
    {
        bail!("the old custody domain was not standing alone");
    }
    let temperature_first = admit(session, LAMP_HOT)?;
    if session.record_count() != 3 || session.standing("lamp", "dawn", "is", "hot") != Some("unverified") || !derived(session).is_empty() {
        bail!("one temperature witness was treated as established");
    }
    let temperature_second = admit(session, LAMP_HOT_2)?;
    if session.record_count() != 3 || derived(session) != vec![CONCLUSION.to_string()] || stored(session) {
        bail!("the new temperature fact did not form the unstored conclusion");
    }
    let _ = admit(session, LAMP_FROST)?;
    let _ = admit(session, LAMP_FROST_2)?;
    let _ = admit(session, BELL_OPEN)?;
    let _ = admit(session, BELL_OPEN_2)?;
    let lines = derived(session);
    if session.record_count() != 5
        || lines != vec![CONCLUSION.to_string()]
        || lines.iter().any(|line| line.contains("open") || line.contains("frost"))
        || session.standing("oak", "dawn", "is", "hot").is_some()
        || session.standing("bell", "dawn", "is", "open") != Some("consistent")
        || session.standing("lamp", "frost", "is", "hot") != Some("consistent")
        || stored(session)
    {
        bail!("a second domain or context entered the conclusion");
    }
    Ok(Supports { custody_first, custody_second, temperature_first, temperature_second })
}

fn derived(session: &Session) -> Vec<String> {
    let facts = session.facts();
    let mut lines = Vec::new();
    for (holder, context, relation, thing, standing) in &facts {
        if relation != "holds" || standing != "consistent" {
            continue;
        }
        for (entity, ctx, rel, attr, state) in &facts {
            if entity == thing && ctx == context && rel == "is" && state == "consistent" && (*attr == "hot" || *attr == "cold") {
                lines.push(format!("{holder} holds a {attr} {thing} at {context}"));
            }
        }
    }
    lines.sort();
    lines.dedup();
    lines
}

fn stored(session: &Session) -> bool {
    session.facts().iter().any(|fact| {
        session.kept_evidence(&fact.0, &fact.1, &fact.2, &fact.3).iter().any(|item| item == CONCLUSION)
            || format!("{} {} {} at {}", fact.0, fact.2, fact.3, fact.1) == CONCLUSION
    })
}

fn admit(session: &mut Session, document: &[u8]) -> Result<String> {
    session.note_external(document).ok_or_else(|| anyhow::anyhow!("document was not new evidence"))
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
    fn a_cross_domain_conclusion_is_not_stored_and_either_witness_removes_it() {
        let root = std::env::temp_dir().join(format!("maslow_v0132_synthesis_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        read(&root).unwrap();
        reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
