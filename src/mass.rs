//! v0.10.138. The installed reader is not trained.
//! Hue stays the recorded miss. This command reads operation-row scores.
//! A new sealed suite counts how often the operation span misses `is` or `not`.
//! No sentence is selected because a clash succeeded. Step 4 is not closed.

use crate::ablate::FRESH;
use crate::budget::holdout;
use crate::compiler::{checkpoint_layout, trained_sentences};
use crate::cross::wide;
use crate::even::UNTOUCHED;
use crate::foundation::{structurally_parsed, Session, LEADING_PARAMETERS, LEADING_READER};
use crate::own::{lesson, HELD};
use crate::paired::RESERVED;
use crate::route::{live_mass, seated, ServeMode, OWN_FILE};
use crate::spread::uses_content;
use anyhow::{bail, Result};
use std::path::Path;

const HUE: &str = "addax is white at coulee";
const HUE_RECORDED: &str = "addax|coulee||white";
const LEDGER: &str = "maslow_v01138_ledger.json";
const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true.";
const COLORS: [&str; 8] = ["white", "black", "blue", "green", "yellow", "gray", "dark", "orange"];

struct Seen {
    kind: &'static str,
    source: &'static str,
    sentence: &'static str,
    color: &'static str,
    recorded: &'static str,
}

const SEEN: &[Seen] = &[
    Seen { kind: "affirmative", source: "walk", sentence: "quoll is gray at voel", color: "gray", recorded: "is" },
    Seen { kind: "affirmative", source: "stand", sentence: "hyrax is gray at shingle", color: "gray", recorded: "is" },
    Seen { kind: "affirmative", source: "stand", sentence: "serval is white at erg", color: "white", recorded: "is" },
    Seen { kind: "affirmative", source: "batch", sentence: "civet is white at swale", color: "white", recorded: "is" },
    Seen { kind: "affirmative", source: "batch", sentence: "bilby is gray at gulch", color: "gray", recorded: "is" },
    Seen { kind: "affirmative", source: "batch", sentence: "saiga is yellow at corrie", color: "yellow", recorded: "is" },
    Seen { kind: "affirmative", source: "batch", sentence: "coati is green at oasis", color: "green", recorded: "is" },
    Seen { kind: "negative", source: "stand", sentence: "nyala is not dark at nullah", color: "dark", recorded: "is not" },
    Seen { kind: "negative", source: "batch", sentence: "kudu is not dark at cirque", color: "dark", recorded: "is not" },
    Seen { kind: "negative", source: "batch", sentence: "oribi is not blue at atoll", color: "blue", recorded: "is not" },
    Seen { kind: "negative", source: "batch", sentence: "fossa is not orange at karoo", color: "orange", recorded: "is not" },
    Seen { kind: "miss", source: "stand", sentence: "bongo is green at playa", color: "green", recorded: "" },
    Seen { kind: "partial", source: "batch", sentence: "okapi is not black at butte", color: "black", recorded: "is not" },
];

struct Pair {
    entity: &'static str,
    color: &'static str,
    place: &'static str,
}

const SEALED: &[Pair] = &[
    Pair { entity: "goral", color: "white", place: "donga" },
    Pair { entity: "kulan", color: "black", place: "esker" },
    Pair { entity: "urial", color: "blue", place: "ghyll" },
    Pair { entity: "tahr", color: "green", place: "hamada" },
    Pair { entity: "nilgai", color: "yellow", place: "jebel" },
    Pair { entity: "puku", color: "gray", place: "oxbow" },
    Pair { entity: "eland", color: "dark", place: "pingo" },
    Pair { entity: "duiker", color: "orange", place: "sabkha" },
    Pair { entity: "impala", color: "white", place: "cuesta" },
    Pair { entity: "topi", color: "black", place: "bajada" },
    Pair { entity: "beisa", color: "blue", place: "kopje" },
    Pair { entity: "lechwe", color: "green", place: "yardang" },
    Pair { entity: "hirola", color: "yellow", place: "barchan" },
    Pair { entity: "dibatag", color: "gray", place: "veld" },
    Pair { entity: "blesbok", color: "dark", place: "scarp" },
    Pair { entity: "gemsbok", color: "orange", place: "arroyo" },
];

const ALREADY: &[&str] = &[
    "civet", "okapi", "bilby", "kudu", "saiga", "oribi", "coati", "fossa", "quoll", "swale", "butte", "gulch", "cirque", "corrie", "atoll", "oasis", "karoo", "voel", "ridge",
    "hyrax", "shingle", "gerenuk", "serval", "erg", "scree", "bongo", "playa", "nyala", "nullah", "addax", "coulee",
];

pub fn run(dir: &Path) -> Result<()> {
    let installed = dir.join(OWN_FILE);
    if !installed.is_file() { bail!("the installed reader is not on disk") }
    let root = dir.join("maslow_v01138_mass");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let stored = root.join(OWN_FILE);
    std::fs::copy(&installed, &stored)?;
    let before = std::fs::read(&installed)?;
    let locked = crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok());
    let exe = std::env::current_exe()?;
    println!("=== MASS v0.10.138 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained again.");
    println!("Hue stays the recorded miss. Operation scores are read. No sentence is selected.");
    println!("route paraphrase not scored. the original twenty are not this measurement.");
    let read = spawn(&exe, &root, "mass-read")?;
    println!("{read}");
    if std::fs::read(&installed)? != before || std::fs::read(&stored)? != before { bail!("the installed file changed") }
    if locked.is_some() && crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok()) != locked { bail!("the locked checkpoint changed") }
    if !read.contains(FROZEN)
        || !read.contains("hue preserved true. hue result not rewritten.")
        || !read.contains("admitted 0.")
        || !read.contains("clash not applied.")
        || !read.contains("serve called false.")
        || !read.contains("suite is not a phase 1 sentence.")
        || !read.contains("step 4 closed false.")
        || !read.contains("PASS: the mass read held.")
    {
        bail!("mass read did not hold")
    }
    let reload = spawn(&exe, &root, "mass-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.")
        || !reload.contains("reader opened false.")
        || !reload.contains("admitted 0.")
        || !reload.contains("PASS: the mass reload held.")
    {
        bail!("mass reload did not hold")
    }
    if std::fs::read(&installed)? != before { bail!("the installed file changed after reload") }
    println!("operation scores recorded. phase 1 not closed. phase 2 not run. phase 3 not run. step 4 closed false.");
    println!("PASS: the mass protocol held. A score is not a selected sentence.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    guard()?;
    let Some((path, mode)) = seated(dir) else { bail!("the installed file is not here") };
    if mode != ServeMode::Own || path != dir.join(OWN_FILE) { bail!("seated did not open the installed file") }
    let (blocks, window) = checkpoint_layout(&path)?;
    if blocks != 1 || window != 32 { bail!("the seated file is not the one-block window") }
    let before = std::fs::read(&path)?;
    println!("{FROZEN}");
    println!("seated own true. blocks {blocks}. window {window}. parameters {LEADING_PARAMETERS}.");
    println!("hue preserved true. hue result not rewritten.");
    println!("recorded hue {HUE_RECORDED}. operation word white. relation empty. admitted 0. clash not applied.");
    let mut session = Session::blank();
    print_sentence(&mut session, &path, mode, "inspection", "hue", "miss", HUE, "white", "")?;
    let mut affirmative = 0usize;
    let mut negative = 0usize;
    let mut misses = 0usize;
    let mut partial = 0usize;
    for row in SEEN {
        print_sentence(&mut session, &path, mode, "seen", row.source, row.kind, row.sentence, row.color, row.recorded)?;
        match row.kind {
            "affirmative" => affirmative += 1,
            "negative" => negative += 1,
            "miss" => misses += 1,
            "partial" => partial += 1,
            _ => bail!("a seen row has no kind"),
        }
    }
    println!("seen affirmative {affirmative}. seen negative {negative}. seen miss {misses}. seen partial {partial}.");
    let mut sum_hit_is = 0usize;
    let mut mean_hit_is = 0usize;
    let mut sum_hit_not = 0usize;
    let mut mean_hit_not = 0usize;
    let mut sum_color = 0usize;
    let mut mean_color = 0usize;
    let mut sum_empty = 0usize;
    let mut mean_empty = 0usize;
    for pair in SEALED {
        let affirmative_sentence = pair.affirmative();
        let negative_sentence = pair.negative();
        let (sum_hit, mean_hit, sum_on_color, mean_on_color, sum_gap, mean_gap) = print_sentence(&mut session, &path, mode, "sealed", "new", "affirmative", &affirmative_sentence, pair.color, "")?;
        if sum_hit { sum_hit_is += 1; }
        if mean_hit { mean_hit_is += 1; }
        if sum_on_color { sum_color += 1; }
        if mean_on_color { mean_color += 1; }
        if sum_gap { sum_empty += 1; }
        if mean_gap { mean_empty += 1; }
        let (sum_hit, mean_hit, sum_on_color, mean_on_color, sum_gap, mean_gap) = print_sentence(&mut session, &path, mode, "sealed", "new", "negative", &negative_sentence, pair.color, "")?;
        if sum_hit { sum_hit_not += 1; }
        if mean_hit { mean_hit_not += 1; }
        if sum_on_color { sum_color += 1; }
        if mean_on_color { mean_color += 1; }
        if sum_gap { sum_empty += 1; }
        if mean_gap { mean_empty += 1; }
    }
    let pairs = SEALED.len();
    let sentences = pairs * 2;
    println!("sealed pairs {pairs}. sealed sentences {sentences}.");
    println!("sealed sum operation is {sum_hit_is} of {pairs}. sealed mean operation is {mean_hit_is} of {pairs}.");
    println!("sealed sum operation not {sum_hit_not} of {pairs}. sealed mean operation not {mean_hit_not} of {pairs}.");
    println!("sealed sum operation on color {sum_color} of {sentences}. sealed mean operation on color {mean_color} of {sentences}.");
    println!("sealed sum relation empty {sum_empty} of {sentences}. sealed mean relation empty {mean_empty} of {sentences}.");
    println!("suite is not a phase 1 sentence. no sentence selected.");
    println!("admitted 0. clash not applied. serve called false.");
    println!("phase 1 not closed. phase 2 not run. phase 3 not run.");
    println!("reader released true. step 4 closed false.");
    if std::fs::read(&path)? != before { bail!("the installed file changed") }
    session.save(&dir.join(LEDGER))?;
    println!("PASS: the mass read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let session = Session::load(&dir.join(LEDGER))?;
    println!("Checkpoint loaded: false. Forwards 0.");
    if !session.neural_facts().is_empty() { bail!("a score stored a fact") }
    println!("admitted 0. clash not applied. reader opened false.");
    println!("hue preserved true. phase 1 not closed. phase 2 not run. phase 3 not run.");
    println!("step 4 closed false.");
    println!("PASS: the mass reload held.");
    Ok(())
}

fn print_sentence(session: &mut Session, path: &Path, mode: ServeMode, arm: &str, source: &str, kind: &str, sentence: &str, color: &str, prior: &str) -> Result<(bool, bool, bool, bool, bool, bool)> {
    let turn = live_mass(session, path, mode, sentence)?;
    if turn.route != "neural" { bail!("the frame path answered `{sentence}`") }
    if turn.parameters != LEADING_PARAMETERS { bail!("the seated file is not {LEADING_PARAMETERS} parameters") }
    let sum_winner = first_max(&turn.masses, false);
    let mean_winner = first_max(&turn.masses, true);
    if sum_winner != turn.sum_operation || mean_winner != turn.mean_operation {
        bail!("the operation mass does not match the decoder");
    }
    let (is_sum, is_mean) = score_of(&turn.masses, "is");
    let (not_sum, not_mean) = score_of(&turn.masses, "not");
    let (color_sum, color_mean) = score_of(&turn.masses, color);
    println!("mass `{sentence}` arm {arm} source {source} kind {kind} sum {} mean {}.", turn.sum, turn.mean);
    println!("operation sum {}.", scores(&turn.masses, false));
    println!("operation mean {}.", scores(&turn.masses, true));
    println!("operation winner sum {sum_winner} mean {mean_winner}. is sum {is_sum:.4} mean {is_mean:.4}. not sum {not_sum:.4} mean {not_mean:.4}. {color} sum {color_sum:.4} mean {color_mean:.4}.");
    if arm == "seen" {
        if prior.is_empty() { println!("prior relation empty."); } else { println!("prior relation {prior}."); }
    }
    let sum_hit = copula_hit(sentence, sum_winner);
    let mean_hit = copula_hit(sentence, mean_winner);
    let sum_color = sum_winner == color;
    let mean_color = mean_winner == color;
    let sum_empty = sum_winner != "is" && sum_winner != "not";
    let mean_empty = mean_winner != "is" && mean_winner != "not";
    println!("operation hit sum {sum_hit}. operation hit mean {mean_hit}. relation empty sum {sum_empty}. relation empty mean {mean_empty}. forwards {}.", turn.forwards);
    Ok((sum_hit, mean_hit, sum_color, mean_color, sum_empty, mean_empty))
}

fn copula_hit(sentence: &str, winner: &str) -> bool {
    let want = if sentence.contains(" is not ") { "not" } else { "is" };
    winner == want
}

fn first_max(masses: &[(String, f32, f32)], mean: bool) -> &str {
    let mut best = "";
    let mut score = f32::NEG_INFINITY;
    for (word, sum, mean_score) in masses {
        let value = if mean { *mean_score } else { *sum };
        if value > score {
            score = value;
            best = word;
        }
    }
    best
}

fn score_of(masses: &[(String, f32, f32)], word: &str) -> (f32, f32) {
    masses.iter().find(|item| item.0 == word).map(|item| (item.1, item.2)).unwrap_or((0.0, 0.0))
}

fn scores(masses: &[(String, f32, f32)], mean: bool) -> String {
    masses.iter().map(|(word, sum, mean_score)| format!("{word} {:.4}", if mean { mean_score } else { sum })).collect::<Vec<_>>().join(" ")
}

impl Pair {
    fn affirmative(&self) -> String {
        format!("{} is {} at {}", self.entity, self.color, self.place)
    }

    fn negative(&self) -> String {
        format!("{} is not {} at {}", self.entity, self.color, self.place)
    }
}

fn guard() -> Result<()> {
    if SEEN.iter().filter(|row| row.kind == "affirmative").count() != 7 { bail!("the affirmative comparison moved") }
    if SEEN.iter().filter(|row| row.kind == "negative").count() != 4 { bail!("the negative comparison moved") }
    if SEEN.iter().filter(|row| row.kind == "miss").count() != 1 { bail!("the recorded miss moved") }
    if SEEN.iter().filter(|row| row.kind == "partial").count() != 1 { bail!("the partial row moved") }
    if SEEN.iter().any(|row| row.sentence == HUE) { bail!("hue was copied into the comparison") }
    if SEALED.len() != 16 { bail!("the sealed suite moved") }
    let mut names = std::collections::BTreeSet::new();
    let mut color_counts = [0usize; 8];
    for pair in SEALED {
        let affirmative = pair.affirmative();
        let negative = pair.negative();
        if affirmative.len() > 32 || negative.len() > 32 { bail!("a sealed sentence does not fit the window") }
        if structurally_parsed(&affirmative) || structurally_parsed(&negative) { bail!("the parser reads a sealed sentence") }
        if affirmative == HUE || negative == HUE { bail!("a sealed sentence is the hue sentence") }
        if SEEN.iter().any(|row| row.sentence == affirmative || row.sentence == negative) { bail!("a sealed sentence was already run") }
        if !COLORS.contains(&pair.color) { bail!("a sealed color is outside the closed family") }
        color_counts[COLORS.iter().position(|color| *color == pair.color).unwrap()] += 1;
        for word in [pair.entity, pair.place] {
            if !names.insert(word) { bail!("{word} repeated") }
            if uses_content(word) { bail!("{word} is in the spread lesson") }
            if HELD.iter().any(|held| held.entity == word || held.context == word) { bail!("{word} is in the held eight") }
            if FRESH.iter().any(|held| held.entity == word || held.context == word) { bail!("{word} is in the fresh eight") }
            if UNTOUCHED.iter().any(|held| held.entity == word || held.context == word) { bail!("{word} is in the untouched eight") }
            if RESERVED.iter().any(|held| held.entity == word || held.context == word) { bail!("{word} is in the reserved eight") }
            if wide().iter().chain(holdout().iter()).any(|held| held.entity == word || held.context == word) { bail!("{word} is in the wide set") }
            if lesson()?.iter().any(|held| held.entity == word || held.context == word) { bail!("{word} is in the own lesson") }
            if trained_sentences().iter().any(|line| line.split_whitespace().any(|found| found == word)) { bail!("{word} is in the base corpus") }
            if ALREADY.contains(&word) { bail!("{word} was already used") }
        }
    }
    if color_counts.iter().any(|count| *count != 2) { bail!("the colors are not balanced") }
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
    use super::*;

    #[test]
    fn the_suite_is_sealed_and_balanced() {
        guard().unwrap();
        assert_eq!(SEALED.len() * 2, 32);
        assert!(SEALED.iter().all(|pair| pair.negative() == pair.affirmative().replacen(" is ", " is not ", 1)));
    }

    #[test]
    fn a_tie_keeps_the_earlier_word() {
        let masses = vec![("is".into(), 0.2, 0.2), ("white".into(), 0.2, 0.4)];
        assert_eq!(first_max(&masses, false), "is");
        assert_eq!(first_max(&masses, true), "white");
        assert!(copula_hit("goral is white at donga", "is"));
        assert!(!copula_hit("goral is white at donga", "white"));
        assert!(copula_hit("goral is not white at donga", "not"));
        assert!(!copula_hit("goral is not white at donga", "is"));
    }

    #[test]
    fn hue_is_not_a_candidate() {
        assert_eq!(HUE_RECORDED, "addax|coulee||white");
        assert!(FROZEN.contains("steps 0."));
        assert!(SEALED.iter().all(|pair| pair.entity != "addax" && pair.place != "coulee"));
        assert!(SEEN.iter().all(|row| row.sentence != HUE));
    }
}
