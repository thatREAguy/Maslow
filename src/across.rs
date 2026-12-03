//! v0.10.33 stage 3.
//! The same supplied schema joins structural ids through holds, blocks, and follows.
//! A conclusion needs two live witnesses. One remaining witness removes it.
//! No new relation is added to the parser. The reader is not opened.

use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use std::path::Path;

const BEFORE: &str = "maslow_v0133_before.json";
const AFTER: &str = "maslow_v0133_after.json";
const LINE_BLOCKS: &str = "n0007 blocks a hot n0008 at market";
const LINE_FOLLOWS: &str = "n0010 follows a cold n0011 at storm";
const LINE_HOLDS: &str = "n0012 holds a hot n0013 at dawn";

const TOUCHES: &[u8] = b"n0007 touches n0008 at market";
const BLOCKS: &[u8] = b"n0007 blocks n0008 at market";
const BLOCKS_2: &[u8] = b"n0007 blocks n0008 at market\nwitness";
const FOLLOWS: &[u8] = b"n0010 follows n0011 at storm";
const FOLLOWS_2: &[u8] = b"n0010 follows n0011 at storm\nwitness";
const HOLDS: &[u8] = b"n0012 holds n0013 at dawn";
const HOLDS_2: &[u8] = b"n0012 holds n0013 at dawn\nwitness";
const OPEN_LINK: &[u8] = b"n0007 blocks n0014 at market";
const OPEN_LINK_2: &[u8] = b"n0007 blocks n0014 at market\nwitness";
const HOT: &[u8] = b"n0008 is hot at market";
const HOT_2: &[u8] = b"n0008 is hot at market\nwitness";
const COLD: &[u8] = b"n0011 is cold at storm";
const COLD_2: &[u8] = b"n0011 is cold at storm\nwitness";
const HELD_HOT: &[u8] = b"n0013 is hot at dawn";
const HELD_HOT_2: &[u8] = b"n0013 is hot at dawn\nwitness";
const FROST: &[u8] = b"n0008 is hot at frost";
const FROST_2: &[u8] = b"n0008 is hot at frost\nwitness";
const OPEN: &[u8] = b"n0014 is open at market";
const OPEN_2: &[u8] = b"n0014 is open at market\nwitness";
const LONELY: &[u8] = b"n0099 is hot at market";
const LONELY_2: &[u8] = b"n0099 is hot at market\nwitness";

struct Supports {
    blocks_second: String,
    hot_second: String,
}

pub fn run(dir: &Path) -> Result<()> {
    let root = dir.join("maslow_v0133_across");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let exe = std::env::current_exe()?;
    println!("=== ACROSS v0.10.33 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. This command does not open that reader.");
    let read = spawn(&exe, &root, "across-read")?;
    println!("{read}");
    if !read.contains("PASS: the across read held.") {
        bail!("across read did not hold");
    }
    let reload = spawn(&exe, &root, "across-reload")?;
    println!("{reload}");
    if !reload.contains("PASS: the across reload held.") || !reload.contains("Checkpoint loaded: false. Forwards 0.") {
        bail!("across reload did not hold");
    }
    println!("PASS: the across protocol held. A filled schema is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let mut session = Session::blank();
    let supports = drive(&mut session)?;
    session.save(&dir.join(BEFORE))?;
    if !session.withdraw(HOT_2, &supports.hot_second) {
        bail!("the second hot witness was not withdrawn");
    }
    let hot_lines = derived(&session);
    let hot_standing = session.standing("n0008", "market", "is", "hot") == Some("consistent");
    let hot_live = session.live_witnesses("n0008", "market", "is", "hot");
    if hot_lines != kept_pair() || !hot_standing || hot_live != 1 || stored(&session) || named_cast(&session) {
        bail!("one hot witness still supported the blocks conclusion: {hot_lines:?} live {hot_live}");
    }
    let records = session.record_count();
    session.save(&dir.join(AFTER))?;
    let mut other = Session::blank();
    let other_supports = drive(&mut other)?;
    if !other.withdraw(BLOCKS_2, &other_supports.blocks_second) {
        bail!("the second blocks witness was not withdrawn");
    }
    let blocks_lines = derived(&other);
    let blocks_standing = other.standing("n0007", "market", "blocks", "n0008") == Some("consistent");
    let blocks_live = other.live_witnesses("n0007", "market", "blocks", "n0008");
    if blocks_lines != kept_pair() || !blocks_standing || blocks_live != 1 || stored(&other) || other.record_count() != records {
        bail!("one blocks witness still supported the blocks conclusion: {blocks_lines:?} live {blocks_live}");
    }
    println!("unknown relation touches stored false. named entities used false. parser relation added false.");
    println!("one relation witness derived false. old relations alone derived false.");
    println!("one temperature witness derived false. live 1.");
    println!("derived {LINE_BLOCKS}. {LINE_FOLLOWS}. {LINE_HOLDS}. stored false.");
    println!("openness crossed false. other context crossed false. unlinked entity crossed false.");
    println!("one hot witness withdrawn. standing consistent. live 1. blocks derived false. follows kept true. holds kept true.");
    println!("one blocks witness withdrawn. standing consistent. live 1. blocks derived false. follows kept true. holds kept true.");
    println!("records {records}. neural opens 0. forwards 0. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the across read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let before = Session::load(&dir.join(BEFORE))?;
    let after = Session::load(&dir.join(AFTER))?;
    if derived(&before) != all_three() || stored(&before) || named_cast(&before) || before.record_count() != 10 {
        bail!("reload did not keep the three unstored conclusions");
    }
    if derived(&after) != kept_pair()
        || after.live_witnesses("n0008", "market", "is", "hot") != 1
        || after.standing("n0008", "market", "is", "hot") != Some("consistent")
        || stored(&after)
        || after.record_count() != 10
    {
        bail!("reload kept the blocks conclusion after one hot witness was withdrawn");
    }
    println!("=== ACROSS RELOAD v0.10.33 ===");
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("before withdrawal derived 3. after one witness derived 2. stored false. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the across reload held.");
    Ok(())
}

fn drive(session: &mut Session) -> Result<Supports> {
    if session.note_external(TOUCHES).is_some() || session.record_count() != 0 {
        bail!("an unknown relation was stored");
    }
    let _ = admit(session, BLOCKS)?;
    if session.record_count() != 1 || session.live_witnesses("n0007", "market", "blocks", "n0008") != 1 || !derived(session).is_empty() {
        bail!("one relation witness was treated as established");
    }
    let blocks_second = admit(session, BLOCKS_2)?;
    let _ = admit(session, FOLLOWS)?;
    let _ = admit(session, FOLLOWS_2)?;
    let _ = admit(session, HOLDS)?;
    let _ = admit(session, HOLDS_2)?;
    let _ = admit(session, OPEN_LINK)?;
    let _ = admit(session, OPEN_LINK_2)?;
    if session.record_count() != 4 || !derived(session).is_empty() || named_cast(session) {
        bail!("relations alone formed a conclusion");
    }
    let _ = admit(session, HOT)?;
    if session.live_witnesses("n0008", "market", "is", "hot") != 1 || !derived(session).is_empty() {
        bail!("one temperature witness formed a conclusion");
    }
    let hot_second = admit(session, HOT_2)?;
    if derived(session) != vec![LINE_BLOCKS.to_string()] || session.live_witnesses("n0008", "market", "is", "hot") != 2 {
        bail!("blocks did not join the new temperature fact");
    }
    let _ = admit(session, COLD)?;
    let _ = admit(session, COLD_2)?;
    let _ = admit(session, HELD_HOT)?;
    let _ = admit(session, HELD_HOT_2)?;
    let _ = admit(session, FROST)?;
    let _ = admit(session, FROST_2)?;
    let _ = admit(session, OPEN)?;
    let _ = admit(session, OPEN_2)?;
    let _ = admit(session, LONELY)?;
    let _ = admit(session, LONELY_2)?;
    if session.record_count() != 10 || derived(session) != all_three() || stored(session) || named_cast(session) {
        bail!("the three joins were not exact: {:?}", derived(session));
    }
    if session.standing("n0014", "market", "is", "open") != Some("consistent") || session.standing("n0099", "market", "is", "hot") != Some("consistent") {
        bail!("a control fact was not established");
    }
    Ok(Supports { blocks_second, hot_second })
}

fn all_three() -> Vec<String> {
    let mut lines = vec![LINE_BLOCKS.to_string(), LINE_FOLLOWS.to_string(), LINE_HOLDS.to_string()];
    lines.sort();
    lines
}

fn kept_pair() -> Vec<String> {
    let mut lines = vec![LINE_FOLLOWS.to_string(), LINE_HOLDS.to_string()];
    lines.sort();
    lines
}

fn derived(session: &Session) -> Vec<String> {
    let facts = session.facts();
    let mut lines = Vec::new();
    for (holder, context, relation, thing, standing) in &facts {
        if !matches!(relation.as_str(), "holds" | "blocks" | "follows") || standing == "retracted" || standing == "contradicted" {
            continue;
        }
        if session.live_witnesses(holder, context, relation, thing) < 2 {
            continue;
        }
        for (entity, ctx, rel, attr, state) in &facts {
            if entity == thing
                && ctx == context
                && rel == "is"
                && matches!(attr.as_str(), "hot" | "cold")
                && state != "retracted"
                && state != "contradicted"
                && session.live_witnesses(entity, ctx, rel, attr) >= 2
            {
                lines.push(format!("{holder} {relation} a {attr} {thing} at {context}"));
            }
        }
    }
    lines.sort();
    lines.dedup();
    lines
}

fn stored(session: &Session) -> bool {
    const LINES: [&str; 3] = [LINE_BLOCKS, LINE_FOLLOWS, LINE_HOLDS];
    session.facts().iter().any(|fact| {
        let rendered = format!("{} {} {} at {}", fact.0, fact.2, fact.3, fact.1);
        LINES.contains(&rendered.as_str()) || session.kept_evidence(&fact.0, &fact.1, &fact.2, &fact.3).iter().any(|item| LINES.contains(&item.as_str()))
    })
}

fn named_cast(session: &Session) -> bool {
    const NAMED: [&str; 5] = ["oak", "kettle", "river", "bell", "lamp"];
    session.facts().iter().any(|fact| NAMED.contains(&fact.0.as_str()) || NAMED.contains(&fact.3.as_str()))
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
    fn structural_ids_join_three_relations_and_one_witness_removes_that_join() {
        let root = std::env::temp_dir().join(format!("maslow_v0133_across_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        read(&root).unwrap();
        reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
