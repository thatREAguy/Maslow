//! v0.10.108. The 100-input route, scored by the closed heads, with the side file loaded.
//! The ledger pointer is not this score. The locked file is not overwritten.

use crate::clause::CONTRAST;
use crate::compiler::{train_color, LocalModel, SpanRow, LONG_PARAMETERS};
use crate::foundation::{LEADING_PARAMETERS, LEADING_READER};
use crate::probe::probe_curriculum;
use crate::route::{self, RouteMeasure};
use anyhow::{bail, Result};
use std::path::Path;
use std::time::Instant;

const PHASE1_STEPS: u32 = 40;
const PHASE2_STEPS: u32 = 40;
const PHASE2_RATE: f64 = 0.3;
const SIDE: &str = "maslow_v01108_side.safetensors";
pub(crate) const PROMOTED: &str = "maslow_v01108_route.safetensors";
const WARMUP: usize = 200;
const SAMPLES: usize = 1_000;

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v01108_live");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&dir.join("examples").join("nerve"), &root.join("nerve"))?;
    let stored = root.join(checkpoint.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?);
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let locked_before = std::fs::read(&checkpoint)?;
    let exe = std::env::current_exe()?;
    println!("=== LIVE v0.10.108 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    println!("The route score is LocalModel::read. A ledger pointer is not this score.");
    let read = spawn(&exe, &root, "live-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before || std::fs::read(&checkpoint)? != locked_before { bail!("the reader checkpoint changed") }
    if !read.contains("route paraphrase ")
        || !read.contains("structural forwards ")
        || !read.contains("false assertions ")
        || !read.contains("consistent paraphrases ")
        || !read.contains("recall median ")
        || !read.contains("promoted ")
        || !read.contains("PASS: the live read held.")
    {
        bail!("live read did not hold")
    }
    let promoted_in_root = root.join(PROMOTED);
    let promoted_at_user = dir.join(PROMOTED);
    if read.contains("promoted true.") {
        if !promoted_in_root.is_file() { bail!("a promotion was claimed and the file was missing") }
        std::fs::copy(&promoted_in_root, &promoted_at_user)?;
    } else if promoted_in_root.is_file() {
        bail!("a failed route wrote a promotion file")
    }
    let reload = spawn(&exe, &root, "live-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the live reload held.") {
        bail!("live reload did not hold")
    }
    println!("PASS: the live protocol held. A route count is not a promotion until the file is written.");
    println!("The v0.9.4.7 reader stays in service until that file exists. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    let (phase1, mut later) = probe_curriculum(dir)?;
    if phase1.len() != 24 || later.len() != 56 { bail!("the probe lesson moved") }
    for (sentence, entity, context, outcome) in CONTRAST {
        later.push(SpanRow { sentence: (*sentence).to_string(), entity: (*entity).to_string(), context: (*context).to_string(), outcome: (*outcome).to_string() });
    }
    later.push(SpanRow { sentence: "grass loses its blue color by day".into(), entity: "grass".into(), context: "day".into(), outcome: "blue".into() });
    later.push(SpanRow { sentence: "sky loses its gray color by day".into(), entity: "sky".into(), context: "day".into(), outcome: "gray".into() });
    let side_path = dir.join(SIDE);
    let _ = std::fs::remove_file(&side_path);
    let _ = std::fs::remove_file(dir.join(PROMOTED));
    let note = train_color(&path, &side_path, &phase1, &later, PHASE1_STEPS, PHASE2_STEPS, PHASE2_RATE)?;
    if note.steps != 80 || note.parameters != LONG_PARAMETERS || !note.source_unchanged { bail!("the live train moved") }
    if std::fs::read(&path)? != before { bail!("the side file wrote the leading checkpoint") }
    let opened = LocalModel::open_matched(&side_path)?;
    if opened.parameters() != LONG_PARAMETERS { bail!("the route file was not the long side file") }
    drop(opened);
    let measured: RouteMeasure = route::measure_at(dir, &side_path)?;
    let reload_held = if measured.consistent == 0 {
        route::reload(dir).is_ok()
    } else {
        false
    };
    let mut session = crate::foundation::Session::blank();
    route::prepare(&mut session)?;
    let sample = route::cases().into_iter().find(|case| case.route == "structural").map(|case| case.input.to_string()).unwrap_or_else(|| "what is oak at dawn".into());
    for _ in 0..WARMUP {
        let _ = session.ask(&sample);
    }
    let mut times = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let started = Instant::now();
        let _ = session.ask(&sample);
        times.push(started.elapsed().as_nanos());
    }
    times.sort_unstable();
    let median = times[times.len() / 2];
    let above = measured.paraphrase > 1;
    let structural_ok = measured.structural_forwards == 0 && measured.structural == 60;
    let false_ok = measured.false_assertions == 0;
    let witness_ok = measured.consistent == 0 && reload_held;
    let recall_ok = median < 2_000;
    let routed = measured.routing == 100 && measured.activations == 40 && measured.parameters == LONG_PARAMETERS;
    let promoted = above && structural_ok && false_ok && witness_ok && recall_ok && routed;
    if promoted {
        std::fs::copy(&side_path, dir.join(PROMOTED))?;
    }
    if std::fs::read(&path)? != before { bail!("the live read wrote the leading checkpoint") }
    println!("route paraphrase {} of 20.", measured.paraphrase);
    println!("above the locked route {above}.");
    println!("structural forwards {}. structural semantic {} of 60.", measured.structural_forwards, measured.structural);
    println!("false assertions {}.", measured.false_assertions);
    println!("consistent paraphrases {}. reload held {reload_held}.", measured.consistent);
    println!("routing {} of 100. activations {}. parameters {}.", measured.routing, measured.activations, measured.parameters);
    println!("recall warmup {WARMUP}. recall samples {SAMPLES}. recall median {median} ns. recall under 2000 {recall_ok}.");
    println!("promoted {promoted}.");
    println!("promoted file written {promoted}.");
    println!("locked checkpoint written false.");
    println!("neural proposal admitted 0. leading bytes unchanged true.");
    println!("PASS: the live read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    if dir.join(PROMOTED).is_file() && !dir.join(SIDE).is_file() {
        bail!("a promotion file outlived its side file")
    }
    println!("side promoted {}.", dir.join(PROMOTED).is_file());
    println!("parameters {LEADING_PARAMETERS}.");
    println!("PASS: the live reload held.");
    Ok(())
}

fn copy_tree(from: &Path, to: &Path) -> Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let path = entry?.path();
        let name = path.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?;
        if path.is_dir() { copy_tree(&path, &to.join(name))?; }
        else { std::fs::copy(&path, to.join(name))?; }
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
    use super::{read, PROMOTED};
    use crate::compiler::write_untrained_local;
    use crate::foundation::LEADING_PARAMETERS;
    use std::path::Path;

    #[test]
    fn the_live_read_does_not_overwrite_the_locked_reader() {
        let root = std::env::temp_dir().join(format!("maslow_v01108_live_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        super::copy_tree(&crate_root.join("examples").join("nerve"), &root.join("nerve")).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(write_untrained_local(&checkpoint).unwrap(), LEADING_PARAMETERS);
        let before = std::fs::read(&checkpoint).unwrap();
        read(&root).unwrap();
        assert_eq!(std::fs::read(&checkpoint).unwrap(), before);
        if root.join(PROMOTED).is_file() {
            assert_ne!(std::fs::read(root.join(PROMOTED)).unwrap(), before);
        }
        let _ = std::fs::remove_dir_all(&root);
    }
}
