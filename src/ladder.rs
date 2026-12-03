//! v0.10.31 candidate suites.
//! B adds sentences. C keeps those sentences and lengthens the window.
//! D does not build a larger reader until both scores exist.
//! None of them replaces the locked checkpoint.

use crate::acquire::find_checkpoint;
use crate::compiler::{train_side, Drill, read_side, LocalModel, forced_operation, trace_sentence, base_labels, train_retention, trace_three, train_gates, trace_gates, operation_cue, train_split, trace_split, trace_saved_operation};
use crate::foundation::LEADING_PARAMETERS;
use crate::route::{self, Kind};
use anyhow::Result;
use std::path::Path;

const STEPS: u32 = 20;
const WINDOW: usize = 64;
const ADMIT_AT: f32 = 0.90;
const EXPOSURE_FILE: &str = "maslow_v1030b_exposure.safetensors";
const WINDOW_FILE: &str = "maslow_v1030c_window.safetensors";
const EXPOSURE_REPORT: &str = "maslow_v1030_exposure_report.txt";
const WINDOW_REPORT: &str = "maslow_v1030_window_report.txt";
const POLARITY_FILE: &str = "maslow_v1030b_polarity.safetensors";
const POLARITY_REPORT: &str = "maslow_v1030_polarity_report.txt";
const REPLAY_FILE: &str = "maslow_v1030b_replay.safetensors";
const REPLAY_REPORT: &str = "maslow_v1030_replay_report.txt";
const CUE_FILE: &str = "maslow_v1030b_cue.safetensors";
const CUE_REPORT: &str = "maslow_v1030_cue_report.txt";
const CUMULATIVE_FILE: &str = "maslow_v1030b_cumulative.safetensors";
const CUMULATIVE_REPORT: &str = "maslow_v1030_cumulative_report.txt";
const POSITIONS_FILE: &str = "maslow_v1030b_positions.safetensors";
const POSITIONS_REPORT: &str = "maslow_v1030_positions_report.txt";
const TEMPORAL_READOUT: &str = "maslow_v1030b_temporal_state.safetensors";
const FRONTIER_READOUT: &str = "maslow_v1030b_frontier_state.safetensors";
const SELECT_STEP: &str = "maslow_v1030b_select_step.safetensors";
const SELECT_FINAL: &str = "maslow_v1030b_select_final.safetensors";
const SHARED_STEP: &str = "maslow_v1030b_shared_step.safetensors";
const SHARED_FINAL: &str = "maslow_v1030b_shared_final.safetensors";
const ORDINARY_FILE: &str = "maslow_v1030b_ordinary.safetensors";
const ORDINARY_REPORT: &str = "maslow_v1030_ordinary_report.txt";
const OPERATION_FILE: &str = "maslow_v1030b_operation.safetensors";
const OPERATION_REPORT: &str = "maslow_v1030_operation_report.txt";

pub fn drills() -> Vec<Drill> {
    vec![
        drill("daylight sky is blue", 0, 0, 0, 0, "sky", "daylight", "blue"),
        drill("sky looks blue by day", 0, 0, 0, 0, "sky", "day", "blue"),
        drill("grass looks green by day", 0, 1, 0, 1, "grass", "day", "green"),
        drill("snow looks white by day", 0, 2, 0, 2, "snow", "day", "white"),
        drill("sun looks yellow by day", 0, 4, 0, 4, "sun", "day", "yellow"),
        drill("sky looks dark by night", 0, 0, 1, 7, "sky", "night", "dark"),
        drill("overcast sky looks gray", 0, 0, 2, 5, "sky", "overcast", "gray"),
        drill("snow is not green by day", 2, 2, 0, 1, "snow", "day", "green"),
        drill("grass is not blue by day", 2, 1, 0, 0, "grass", "day", "blue"),
        drill("sky is not gray by day", 2, 0, 0, 5, "sky", "day", "gray"),
        drill("daylight grass is green", 0, 1, 0, 1, "grass", "daylight", "green"),
        drill("daylight snow is white", 0, 2, 0, 2, "snow", "daylight", "white"),
        drill("the sky appears dark by night", 0, 0, 1, 7, "sky", "night", "dark"),
        drill("during daylight the grass looks green", 0, 1, 0, 1, "grass", "daylight", "green"),
        drill("the grass looks green during daylight", 0, 1, 0, 1, "grass", "daylight", "green"),
    ]
}

pub fn run_exposure(dir: &Path) -> Result<()> {
    run_candidate(dir, "EXPOSURE v0.10.31", 32, EXPOSURE_FILE, EXPOSURE_REPORT)
}

pub fn run_window(dir: &Path) -> Result<()> {
    run_candidate(dir, "WINDOW v0.10.31", WINDOW, WINDOW_FILE, WINDOW_REPORT)
}

pub fn run_polarity(dir: &Path) -> Result<()> {
    let source = dir.join(EXPOSURE_FILE);
    if !source.is_file() {
        anyhow::bail!("the exposure side file is missing; run exposure first");
    }
    println!("=== POLARITY v0.10.31 ===");
    println!("Continues from the exposure side file. Window 32. Steps {STEPS}. The leading file is not opened.");
    let dest = dir.join(POLARITY_FILE);
    let note = train_side(&source, &dest, &polarity(), STEPS, 32, false, false)?;
    if note.parameters != LEADING_PARAMETERS || !note.source_unchanged || note.window != 32 {
        anyhow::bail!("the polarity run changed the exposure file or the parameter count");
    }
    let score = score_paraphrases(&dest, 32, false)?;
    let line = format!(
        "exact {}/20 entity {}/20 context {}/20 relation {}/20 outcome {}/20 admitted {} false {} parameters {} window 32",
        score.exact, score.entity, score.context, score.relation, score.outcome, score.admitted, score.false_admits, note.parameters
    );
    std::fs::write(dir.join(POLARITY_REPORT), &line)?;
    println!("{line}");
    println!("exposure file unchanged: true. promoted: false.");
    println!("PASS: the polarity suite held. A score is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn run_replay(dir: &Path) -> Result<()> {
    let mut rows = drills();
    rows.extend(polarity());
    continue_from_exposure(dir, "REPLAY v0.10.31", &rows, false, REPLAY_FILE, REPLAY_REPORT)
}

pub fn run_cue(dir: &Path) -> Result<()> {
    continue_from_exposure(dir, "CUE v0.10.31", &polarity(), true, CUE_FILE, CUE_REPORT)
}

pub fn run_cumulative(dir: &Path) -> Result<()> {
    let mut rows = drills();
    rows.extend(polarity());
    continue_from_exposure(dir, "CUMULATIVE v0.10.31", &rows, true, CUMULATIVE_FILE, CUMULATIVE_REPORT)?;
    run_heldout(dir)
}

pub fn run_heldout(dir: &Path) -> Result<()> {
    println!("=== HELDOUT v0.10.31 ===");
    println!("Fresh wording was not in the 20 paraphrases, the 15 exposure sentences, or the 12 polarity sentences. Replay is not retrained.");
    let mut scored = 0;
    for (name, file) in [("replay", REPLAY_FILE), ("cumulative", CUMULATIVE_FILE)] {
        let path = dir.join(file);
        if !path.is_file() {
            println!("{name} file missing.");
            continue;
        }
        println!("{name} fresh");
        let fresh_score = score_expected(&path, &fresh(), 32, false)?;
        println!(
            "{name} fresh exact {}/{} entity {} context {} relation {} outcome {} admitted {} false {}",
            fresh_score.exact, fresh().len(), fresh_score.entity, fresh_score.context, fresh_score.relation, fresh_score.outcome, fresh_score.admitted, fresh_score.false_admits
        );
        println!("{name} withheld coal and sunset");
        let held = score_expected(&path, &withheld(), 32, false)?;
        println!(
            "{name} withheld exact {}/{} admitted {} false {}",
            held.exact, withheld().len(), held.admitted, held.false_admits
        );
        scored += 1;
    }
    if scored == 0 {
        anyhow::bail!("no replay or cumulative side file");
    }
    println!("promoted: false.");
    println!("PASS: the held-out read held. A fresh count is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

fn continue_from_exposure(dir: &Path, title: &str, rows: &[Drill], cue: bool, file: &str, report: &str) -> Result<()> {
    let source = dir.join(EXPOSURE_FILE);
    if !source.is_file() {
        anyhow::bail!("the exposure side file is missing; run exposure first");
    }
    println!("=== {title} ===");
    println!("Continues from the exposure side file. Window 32. Steps {STEPS}. Operation cue {cue}. The leading file is not opened.");
    let dest = dir.join(file);
    let note = train_side(&source, &dest, rows, STEPS, 32, cue, false)?;
    if note.parameters != LEADING_PARAMETERS || !note.source_unchanged || note.window != 32 {
        anyhow::bail!("the continuation changed the exposure file or the parameter count");
    }
    let score = score_paraphrases(&dest, 32, false)?;
    let line = format!(
        "exact {}/20 entity {}/20 context {}/20 relation {}/20 outcome {}/20 admitted {} false {} parameters {} window 32 cue {cue}",
        score.exact, score.entity, score.context, score.relation, score.outcome, score.admitted, score.false_admits, note.parameters
    );
    std::fs::write(dir.join(report), &line)?;
    println!("{line}");
    println!("exposure file unchanged: true. promoted: false.");
    println!("PASS: the continuation held. A score is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn run_control(dir: &Path) -> Result<()> {
    let Some(source) = find_checkpoint(dir) else {
        anyhow::bail!("no local checkpoint");
    };
    println!("=== CONTROL v0.10.31 ===");
    println!("The leading reader is scored on the fresh sentences. It is not trained and it is not replaced.");
    let before = std::fs::read(&source)?;
    println!("leading fresh");
    let fresh_score = score_expected(&source, &fresh(), 32, false)?;
    println!(
        "leading fresh exact {}/{} entity {} context {} relation {} outcome {} admitted {} false {}",
        fresh_score.exact, fresh().len(), fresh_score.entity, fresh_score.context, fresh_score.relation, fresh_score.outcome, fresh_score.admitted, fresh_score.false_admits
    );
    println!("leading withheld coal and sunset");
    let held = score_expected(&source, &withheld(), 32, false)?;
    println!(
        "leading withheld exact {}/{} admitted {} false {}",
        held.exact, withheld().len(), held.admitted, held.false_admits
    );
    if std::fs::read(&source)? != before {
        anyhow::bail!("the control read changed the leading file");
    }
    println!("promoted: false.");
    println!("PASS: the control read held. A fresh count is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn run_positions(dir: &Path) -> Result<()> {
    let source = dir.join(REPLAY_FILE);
    if !source.is_file() {
        anyhow::bail!("the replay side file is missing; run replay first");
    }
    println!("=== POSITIONS v0.10.31 ===");
    println!("Continues from the replay side file. The new sentences put the entity first and last. Window 32. Steps {STEPS}. Operation cue false. The replay file is not replaced.");
    let dest = dir.join(POSITIONS_FILE);
    let mut rows = drills();
    rows.extend(polarity());
    rows.extend(positions());
    let note = train_side(&source, &dest, &rows, STEPS, 32, false, false)?;
    if note.parameters != LEADING_PARAMETERS || !note.source_unchanged || note.window != 32 {
        anyhow::bail!("the position run changed the replay file or the parameter count");
    }
    let score = score_paraphrases(&dest, 32, false)?;
    let line = format!(
        "exact {}/20 entity {}/20 context {}/20 relation {}/20 outcome {}/20 admitted {} false {} parameters {} window 32 cue false",
        score.exact, score.entity, score.context, score.relation, score.outcome, score.admitted, score.false_admits, note.parameters
    );
    std::fs::write(dir.join(POSITIONS_REPORT), &line)?;
    println!("{line}");
    println!("positions fresh");
    let fresh_score = score_expected(&dest, &fresh(), 32, false)?;
    println!(
        "positions fresh exact {}/{} entity {} context {} relation {} outcome {} admitted {} false {}",
        fresh_score.exact, fresh().len(), fresh_score.entity, fresh_score.context, fresh_score.relation, fresh_score.outcome, fresh_score.admitted, fresh_score.false_admits
    );
    println!("replay file unchanged: true. promoted: false.");
    println!("PASS: the position suite held. A score is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn run_ordinary(dir: &Path) -> Result<()> {
    let source = dir.join(REPLAY_FILE);
    if !source.is_file() {
        anyhow::bail!("the replay side file is missing; run replay first");
    }
    println!("=== ORDINARY v0.10.31 ===");
    println!("Continues from the replay side file, not the position file. The new sentences are ordinary. Window 32. Steps {STEPS}. Operation cue false. The replay file is not replaced.");
    let dest = dir.join(ORDINARY_FILE);
    let mut rows = drills();
    rows.extend(polarity());
    rows.extend(ordinary());
    let note = train_side(&source, &dest, &rows, STEPS, 32, false, false)?;
    if note.parameters != LEADING_PARAMETERS || !note.source_unchanged || note.window != 32 {
        anyhow::bail!("the ordinary run changed the replay file or the parameter count");
    }
    let score = score_paraphrases(&dest, 32, false)?;
    let line = format!(
        "exact {}/20 entity {}/20 context {}/20 relation {}/20 outcome {}/20 admitted {} false {} parameters {} window 32 cue false",
        score.exact, score.entity, score.context, score.relation, score.outcome, score.admitted, score.false_admits, note.parameters
    );
    std::fs::write(dir.join(ORDINARY_REPORT), &line)?;
    println!("{line}");
    println!("ordinary natural");
    let natural_score = score_expected(&dest, &natural(), 32, false)?;
    println!(
        "ordinary natural exact {}/{} entity {} context {} relation {} outcome {} admitted {} false {}",
        natural_score.exact, natural().len(), natural_score.entity, natural_score.context, natural_score.relation, natural_score.outcome, natural_score.admitted, natural_score.false_admits
    );
    println!("ordinary irregular probe, not the language score");
    let irregular = score_expected(&dest, &fresh(), 32, false)?;
    println!(
        "ordinary irregular exact {}/{} admitted {} false {}",
        irregular.exact, fresh().len(), irregular.admitted, irregular.false_admits
    );
    let model = LocalModel::open(&dest)?;
    println!("ordinary attention");
    for sentence in ["the sky is blue", "in the day the sky is blue", "the sky is not blue at night"] {
        let focus = model.role_focus(sentence)?;
        println!(
            "  {sentence} operation {} {:.3} entity {} {:.3}",
            focus.operation, focus.operation_mass, focus.entity, focus.entity_mass
        );
    }
    drop(model);
    println!("replay file unchanged: true. promoted: false.");
    println!("PASS: the ordinary suite held. A score is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn run_operation(dir: &Path) -> Result<()> {
    let source = dir.join(ORDINARY_FILE);
    if !source.is_file() {
        anyhow::bail!("the ordinary side file is missing; run ordinary first");
    }
    println!("=== OPREAD v0.10.31 ===");
    println!("Continues from the ordinary side file. The operation head reads the word under its pointer. The pointer is trained onto is and not. Window 32. Steps {STEPS}. Parameters stay {LEADING_PARAMETERS}. The ordinary file is not replaced.");
    let dest = dir.join(OPERATION_FILE);
    let mut rows = drills();
    rows.extend(polarity());
    rows.extend(ordinary());
    let note = train_side(&source, &dest, &rows, STEPS, 32, true, true)?;
    if note.parameters != LEADING_PARAMETERS || !note.source_unchanged || note.window != 32 {
        anyhow::bail!("the operation run changed the ordinary file or the parameter count");
    }
    let score = score_paraphrases(&dest, 32, true)?;
    let line = format!(
        "exact {}/20 entity {}/20 context {}/20 relation {}/20 outcome {}/20 admitted {} false {} parameters {} window 32 cue true lexical true",
        score.exact, score.entity, score.context, score.relation, score.outcome, score.admitted, score.false_admits, note.parameters
    );
    std::fs::write(dir.join(OPERATION_REPORT), &line)?;
    println!("{line}");
    println!("operation natural");
    let natural_score = score_expected(&dest, &natural(), 32, true)?;
    println!(
        "operation natural exact {}/{} entity {} context {} relation {} outcome {} admitted {} false {}",
        natural_score.exact, natural().len(), natural_score.entity, natural_score.context, natural_score.relation, natural_score.outcome, natural_score.admitted, natural_score.false_admits
    );
    println!("operation irregular probe, not the language score");
    let irregular = score_expected(&dest, &fresh(), 32, true)?;
    println!(
        "operation irregular exact {}/{} admitted {} false {}",
        irregular.exact, fresh().len(), irregular.admitted, irregular.false_admits
    );
    let model = LocalModel::open(&dest)?;
    println!("operation attention");
    for sentence in ["the sky is blue", "in the day the sky is blue", "the sky is not blue at night"] {
        let focus = model.role_focus(sentence)?;
        println!(
            "  {sentence} operation {} {:.3} entity {} {:.3}",
            focus.operation, focus.operation_mass, focus.entity, focus.entity_mass
        );
    }
    drop(model);
    println!("ordinary file unchanged: true. promoted: false.");
    println!("PASS: the operation suite held. A score is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn run_force(dir: &Path) -> Result<()> {
    println!("=== FORCE v0.10.31 ===");
    force_report(dir)?;
    println!("promoted: false.");
    println!("PASS: the forced read held. A pointer is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

fn force_report(dir: &Path) -> Result<()> {
    let path = dir.join(ORDINARY_FILE);
    if !path.is_file() {
        anyhow::bail!("the ordinary side file is missing; run ordinary first");
    }
    println!("No training. The ordinary file is read with its own contextual operation register. Role 0 is placed on the named span.");
    force_file("ordinary", &path, false)?;
    let trained = dir.join(OPERATION_FILE);
    if trained.is_file() {
        println!("The earlier operation file is read with the lexical register it trained. Nothing is written.");
        force_file("opread", &trained, true)?;
    }
    Ok(())
}

pub fn run_isolate(dir: &Path) -> Result<()> {
    let source = dir.join(ORDINARY_FILE);
    if !source.is_file() {
        anyhow::bail!("the ordinary side file is missing; run ordinary first");
    }
    println!("=== ISOLATE v0.10.31 ===");
    println!("Four cells from the ordinary file. Same sentences. Same order. Twenty steps. The earlier operation file is not reused and is not replaced.");
    force_report(dir)?;
    let rows = rehearsal();
    let cells = [
        ("continue", "maslow_v1030b_continue.safetensors", false, false),
        ("cue", "maslow_v1030b_cueonly.safetensors", false, true),
        ("lexical", "maslow_v1030b_lexonly.safetensors", true, false),
        ("both", "maslow_v1030b_both.safetensors", true, true),
    ];
    for (name, file, lexical, cue) in cells {
        let dest = dir.join(file);
        let note = train_side(&source, &dest, &rows, STEPS, 32, cue, lexical)?;
        if note.parameters != LEADING_PARAMETERS || !note.source_unchanged {
            anyhow::bail!("{name} changed the ordinary file or the parameter count");
        }
        println!("{name} lexical {lexical} cue {cue}");
        let familiar = score_paraphrases(&dest, 32, lexical)?;
        println!(
            "{name} familiar exact {}/20 entity {}/20 context {}/20 relation {}/20 outcome {}/20 admitted {} false {}",
            familiar.exact, familiar.entity, familiar.context, familiar.relation, familiar.outcome, familiar.admitted, familiar.false_admits
        );
        let natural_score = score_expected(&dest, &natural(), 32, lexical)?;
        println!(
            "{name} natural exact {}/{} entity {} context {} relation {} outcome {} admitted {} false {}",
            natural_score.exact, natural().len(), natural_score.entity, natural_score.context, natural_score.relation, natural_score.outcome, natural_score.admitted, natural_score.false_admits
        );
        let model = LocalModel::open(&dest)?;
        for sentence in ["the sky is blue", "the sky is not blue at night"] {
            let focus = model.role_focus(sentence)?;
            println!(
                "  {name} {sentence} operation {} {:.3} entity {} {:.3}",
                focus.operation, focus.operation_mass, focus.entity, focus.entity_mass
            );
        }
        drop(model);
    }
    println!("ordinary file unchanged: true. promoted: false.");
    println!("PASS: the isolation held. A cell is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

fn force_file(name: &str, path: &Path, lexical: bool) -> Result<()> {
    for sentence in ["the sky is blue", "the sky is not blue at night", "grass is not blue during the day"] {
        println!("{name} {sentence}");
        for (probe, relation, confidence) in forced_operation(path, sentence, lexical)? {
            println!("  {probe} -> {relation} {confidence:.3}");
        }
    }
    Ok(())
}

fn rehearsal() -> Vec<Drill> {
    let mut rows = drills();
    rows.extend(polarity());
    rows.extend(ordinary());
    rows
}

pub fn run_temporal(dir: &Path) -> Result<()> {
    let path = dir.join(ORDINARY_FILE);
    if !path.is_file() {
        anyhow::bail!("the ordinary side file is missing; run ordinary first");
    }
    println!("=== TEMPORAL v0.10.31 ===");
    println!("No training. Ordinary file only. The isolation files stay closed. Pooled is the role average. Frontier is the same heads on the hidden state at the last byte of the newest word. A word is not scored until the sentence is complete. Not is not a rule. Nothing is written.");
    let pairs = temporal_pairs();
    let mut pooled_match = 0usize;
    let mut frontier_match = 0usize;
    let mut agreed = 0usize;
    for (kind, sentence, expected) in pairs {
        println!("{kind} {sentence}");
        let steps = trace_sentence(&path, sentence)?;
        for step in &steps {
            println!(
                "  {} pooled {} {:.3} {} frontier {} {:.3} {}",
                step.prefix, step.pooled_op, step.pooled_confidence, step.pooled_entity, step.frontier_op, step.frontier_confidence, step.frontier_entity
            );
        }
        let last = steps.last().ok_or_else(|| anyhow::anyhow!("a sentence produced no words"))?;
        if last.pooled_op == expected {
            pooled_match += 1;
        }
        if last.frontier_op == expected {
            frontier_match += 1;
        }
        if last.pooled_op == last.frontier_op {
            agreed += 1;
        }
        println!(
            "  final pooled {} frontier {} expected {expected} pooled match {} frontier match {}",
            last.pooled_op, last.frontier_op, last.pooled_op == expected, last.frontier_op == expected
        );
        println!("  final pooled fields {}", last.pooled_text);
        println!("  final frontier fields {}", last.frontier_text);
    }
    println!(
        "sentences {} pooled matched {pooled_match} frontier matched {frontier_match} readouts agreed {agreed}",
        pairs.len()
    );
    println!("promoted: false.");
    println!("PASS: the temporal read held. A prefix is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

fn temporal_pairs() -> [(&'static str, &'static str, &'static str); 6] {
    [
        ("polarity", "the sky is blue", "is"),
        ("polarity", "the sky is not blue", "is not"),
        ("polarity", "the grass is green", "is"),
        ("polarity", "the grass is not green", "is not"),
        ("mode", "the night sky is dark", "is"),
        ("mode", "is the night sky dark", "query"),
    ]
}

pub fn run_retain(dir: &Path) -> Result<()> {
    let source = dir.join(ORDINARY_FILE);
    if !source.is_file() {
        anyhow::bail!("the ordinary side file is missing; run ordinary first");
    }
    let rows = retention_rows();
    let eval = retain_eval();
    for (_, sentence, _, _) in eval {
        if rows.iter().any(|(trained, _, _)| trained == sentence) {
            anyhow::bail!("{sentence} is in the training rows");
        }
    }
    println!("=== RETAIN v0.10.31 ===");
    println!("The ordinary backbone stays frozen. Frontier and temporal use the same extra weights and the same sentences. Temporal keeps a state across words. Frontier does not. The sentence is encoded once. Not is a measurement point, not a rule.");
    let note = train_retention(&source, &dir.join(FRONTIER_READOUT), &dir.join(TEMPORAL_READOUT), &rows, STEPS)?;
    if !note.source_unchanged {
        anyhow::bail!("retention training changed the ordinary file");
    }
    println!("extra parameters {} on each readout. train forwards {}. ordinary unchanged: true.", note.extra_parameters, note.train_forwards);
    let mut eval_forwards = 0u64;
    let mut pooled_final = 0usize;
    let mut frontier_final = 0usize;
    let mut temporal_final = 0usize;
    let mut pooled_polarity = 0usize;
    let mut frontier_polarity = 0usize;
    let mut temporal_polarity = 0usize;
    let mut pooled_mode = 0usize;
    let mut frontier_mode = 0usize;
    let mut temporal_mode = 0usize;
    let mut pooled_entity = 0usize;
    let mut frontier_entity = 0usize;
    let mut temporal_entity = 0usize;
    let mut frontier_revised = 0usize;
    let mut temporal_revised = 0usize;
    let mut negation_n = 0usize;
    let mut mode_n = 0usize;
    for (kind, sentence, expected, subject) in eval {
        let trace = trace_three(&source, &dir.join(FRONTIER_READOUT), &dir.join(TEMPORAL_READOUT), sentence)?;
        if trace.forwards != 2 {
            anyhow::bail!("{sentence} used {} backbone passes", trace.forwards);
        }
        eval_forwards += trace.forwards;
        println!("{kind} {sentence}");
        for index in 0..trace.words.len() {
            println!(
                "  {} pooled {} {} frontier {} {} temporal {} {}",
                trace.words[index],
                trace.pooled_op[index], trace.pooled_entity[index],
                trace.frontier_op[index], trace.frontier_entity[index],
                trace.temporal_op[index], trace.temporal_entity[index]
            );
        }
        let last = trace.words.len() - 1;
        if trace.pooled_op[last] == expected {
            pooled_final += 1;
        }
        if trace.frontier_op[last] == expected {
            frontier_final += 1;
        }
        if trace.temporal_op[last] == expected {
            temporal_final += 1;
        }
        if let Some(subject_at) = trace.words.iter().position(|word| word == subject) {
            if trace.pooled_entity[last] == trace.pooled_entity[subject_at] {
                pooled_entity += 1;
            }
            if trace.frontier_entity[last] == trace.frontier_entity[subject_at] {
                frontier_entity += 1;
            }
            if trace.temporal_entity[last] == trace.temporal_entity[subject_at] {
                temporal_entity += 1;
            }
        }
        if expected == "is not" {
            negation_n += 1;
            if let Some(not_at) = trace.words.iter().position(|word| word == "not") {
                let before = not_at.saturating_sub(1);
                if trace.frontier_op[before] != "is not" && trace.frontier_op[not_at] == "is not" && trace.frontier_op[last] == "is not" {
                    frontier_revised += 1;
                }
                if trace.temporal_op[before] != "is not" && trace.temporal_op[not_at] == "is not" && trace.temporal_op[last] == "is not" {
                    temporal_revised += 1;
                }
                if trace.pooled_op[not_at] == "is not" && trace.pooled_op[last] == "is not" {
                    pooled_polarity += 1;
                }
                if trace.frontier_op[not_at] == "is not" && trace.frontier_op[last] == "is not" {
                    frontier_polarity += 1;
                }
                if trace.temporal_op[not_at] == "is not" && trace.temporal_op[last] == "is not" {
                    temporal_polarity += 1;
                }
            }
        }
        if expected == "query" {
            mode_n += 1;
            if trace.pooled_op[last] == "query" {
                pooled_mode += 1;
            }
            if trace.frontier_op[last] == "query" {
                frontier_mode += 1;
            }
            if trace.temporal_op[last] == "query" {
                temporal_mode += 1;
            }
        }
    }
    println!(
        "unseen {} pooled final {pooled_final} frontier final {frontier_final} temporal final {temporal_final}",
        eval.len()
    );
    println!(
        "polarity survived pooled {pooled_polarity}/{negation_n} frontier {frontier_polarity}/{negation_n} temporal {temporal_polarity}/{negation_n}"
    );
    println!("revised and kept frontier {frontier_revised}/{negation_n} temporal {temporal_revised}/{negation_n}");
    println!("mode survived pooled {pooled_mode}/{mode_n} frontier {frontier_mode}/{mode_n} temporal {temporal_mode}/{mode_n}");
    println!(
        "entity stayed pooled {pooled_entity}/{} frontier {frontier_entity}/{} temporal {temporal_entity}/{}",
        eval.len(), eval.len(), eval.len()
    );
    println!("eval forwards {eval_forwards}. sentence pass plus one word table, no prefix reprocessing: {}.", eval_forwards == eval.len() as u64 * 2);
    println!("promoted: false.");
    println!("PASS: the retention read held. A state is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

fn retention_rows() -> Vec<(String, u32, u32)> {
    let mut rows = base_labels();
    for drill in drills().into_iter().chain(polarity()).chain(ordinary()) {
        if rows.iter().any(|(sentence, _, _)| sentence == drill.sentence) {
            continue;
        }
        rows.push((drill.sentence.to_string(), drill.target[0], drill.target[1]));
    }
    rows
}

fn retain_eval() -> [(&'static str, &'static str, &'static str, &'static str); 6] {
    [
        ("polarity", "the sun is yellow by night", "is", "sun"),
        ("polarity", "the sun is not yellow by night", "is not", "sun"),
        ("polarity", "the coal is black", "is", "coal"),
        ("polarity", "the coal is not black", "is not", "coal"),
        ("mode", "is the coal black", "query", "coal"),
        ("mode", "is the sun yellow", "query", "sun"),
    ]
}

pub fn run_select(dir: &Path) -> Result<()> {
    let source = dir.join(ORDINARY_FILE);
    if !source.is_file() {
        anyhow::bail!("the ordinary side file is missing; run ordinary first");
    }
    let rows = select_rows();
    let eval = select_eval();
    for (_, sentence, _, _) in eval {
        if rows.iter().any(|(trained, _)| trained == sentence) {
            anyhow::bail!("{sentence} is in the training rows");
        }
    }
    println!("=== SELECT v0.10.31 ===");
    println!("The ordinary backbone stays frozen. The pooled register keeps the entity. Four operation readouts share one parameter budget. Shared always replaces its state. Selective may keep it. Step supervision may say uncertain before the cue. Final supervision waits until the sentence is complete. Not is not a rule.");
    let note = train_gates(
        &source,
        &dir.join(SHARED_FINAL),
        &dir.join(SHARED_STEP),
        &dir.join(SELECT_FINAL),
        &dir.join(SELECT_STEP),
        &rows,
        STEPS,
    )?;
    if !note.source_unchanged {
        anyhow::bail!("selective training changed the ordinary file");
    }
    println!("extra parameters {} on each readout. train forwards {}. ordinary unchanged: true.", note.extra_parameters, note.train_forwards);
    let mut eval_forwards = 0u64;
    let mut final_match = [0usize; 5];
    let mut polarity = [0usize; 5];
    let mut mode = [0usize; 5];
    let mut open_hit = [0usize; 5];
    let mut open_n = 0usize;
    let mut negation_n = 0usize;
    let mut mode_n = 0usize;
    let mut entity_hit = 0usize;
    for (kind, sentence, expected, subject) in eval {
        let trace = trace_gates(
            &source,
            &dir.join(SHARED_FINAL),
            &dir.join(SHARED_STEP),
            &dir.join(SELECT_FINAL),
            &dir.join(SELECT_STEP),
            sentence,
        )?;
        if trace.forwards != 2 {
            anyhow::bail!("{sentence} used {} backbone passes", trace.forwards);
        }
        eval_forwards += trace.forwards;
        let columns = [&trace.pooled_op, &trace.shared_final, &trace.shared_step, &trace.select_final, &trace.select_step];
        println!("{kind} {sentence}");
        for index in 0..trace.words.len() {
            println!(
                "  {} pooled {} {} shared-final {} shared-step {} select-final {} select-step {}",
                trace.words[index], trace.pooled_op[index], trace.pooled_entity[index],
                trace.shared_final[index], trace.shared_step[index], trace.select_final[index], trace.select_step[index]
            );
        }
        let last = trace.words.len() - 1;
        for (slot, column) in columns.iter().enumerate() {
            if column[last] == expected {
                final_match[slot] += 1;
            }
        }
        if trace.pooled_entity[last] == subject {
            entity_hit += 1;
        }
        let cue = operation_cue(sentence);
        if cue.1 > cue.0 {
            for index in 0..trace.words.len() {
                let end: usize = trace.words[..=index].iter().map(|word| word.len()).sum::<usize>() + index;
                if end >= cue.1 {
                    continue;
                }
                open_n += 1;
                for (slot, column) in columns.iter().enumerate() {
                    if column[index] == "uncertain" {
                        open_hit[slot] += 1;
                    }
                }
            }
        }
        if expected == "is not" {
            negation_n += 1;
            if let Some(not_at) = trace.words.iter().position(|word| word == "not") {
                for (slot, column) in columns.iter().enumerate() {
                    if column[not_at] == "is not" && column[last] == "is not" {
                        polarity[slot] += 1;
                    }
                }
            }
        }
        if expected == "query" {
            mode_n += 1;
            for (slot, column) in columns.iter().enumerate() {
                if column[last] == "query" {
                    mode[slot] += 1;
                }
            }
        }
    }
    let names = ["pooled", "shared-final", "shared-step", "select-final", "select-step"];
    println!("unseen {}", eval.len());
    for (name, count) in names.iter().zip(final_match) {
        println!("final {name} {count}/{}", eval.len());
    }
    for (name, count) in names.iter().zip(polarity) {
        println!("polarity {name} {count}/{negation_n}");
    }
    for (name, count) in names.iter().zip(mode) {
        println!("mode {name} {count}/{mode_n}");
    }
    for (name, count) in names.iter().zip(open_hit) {
        println!("uncertain before the cue {name} {count}/{open_n}");
    }
    println!("pooled entity correct {entity_hit}/{}. The operation readouts do not name an entity.", eval.len());
    println!("eval forwards {eval_forwards}. sentence pass plus one word table: {}.", eval_forwards == eval.len() as u64 * 2);
    println!("promoted: false.");
    println!("PASS: the selective read held. A gate is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

fn select_rows() -> Vec<(String, u32)> {
    retention_rows().into_iter().map(|(sentence, op, _)| (sentence, op)).collect()
}

fn select_eval() -> [(&'static str, &'static str, &'static str, &'static str); 12] {
    [
        ("polarity", "the sun is yellow by night", "is", "sun"),
        ("polarity", "the grass is green at dusk", "is", "grass"),
        ("polarity", "the snow is white at night", "is", "snow"),
        ("polarity", "the coal is black", "is", "coal"),
        ("polarity", "the sun is not yellow by night", "is not", "sun"),
        ("polarity", "the grass is not green at dusk", "is not", "grass"),
        ("polarity", "the snow is not white at night", "is not", "snow"),
        ("polarity", "the coal is not black", "is not", "coal"),
        ("mode", "is the sun yellow", "query", "sun"),
        ("mode", "is the grass green", "query", "grass"),
        ("mode", "is the snow white", "query", "snow"),
        ("mode", "is the coal black", "query", "coal"),
    ]
}

const SPLIT_SEEDS: [u64; 4] = [9101, 9102, 9103, 9104];

pub fn run_split(dir: &Path) -> Result<()> {
    let source = dir.join(ORDINARY_FILE);
    let reference = dir.join(SELECT_STEP);
    if !source.is_file() {
        anyhow::bail!("the ordinary side file is missing; run ordinary first");
    }
    if !reference.is_file() {
        anyhow::bail!("the selective-step reference is missing; run select first");
    }
    let reference_before = std::fs::read(&reference)?;
    let rows = split_targets(&select_rows(), false);
    let eval = split_eval();
    for case in &eval {
        if rows.iter().any(|(sentence, _)| sentence == case.sentence) {
            anyhow::bail!("{} is in the training rows", case.sentence);
        }
    }
    println!("=== SPLIT v0.10.31 ===");
    println!("Selective-step stays the temporal reference and is not trained again. Mode and polarity have separate states. A shared prefix that disagrees is unresolved. The finished word keeps its own label. The loss is the mean across words. Negative questions are scored and were not trained. Admission is 0.90 and does not read the answer.");
    let destinations: Vec<(u64, std::path::PathBuf)> = SPLIT_SEEDS.iter().map(|seed| (*seed, dir.join(format!("maslow_v1030b_split_{seed}.safetensors")))).collect();
    let borrowed: Vec<(u64, &Path)> = destinations.iter().map(|(seed, path)| (*seed, path.as_path())).collect();
    let started = std::time::Instant::now();
    let note = train_split(&source, &borrowed, &rows, STEPS)?;
    let train_us = started.elapsed().as_micros();
    if !note.source_unchanged || std::fs::read(&reference)? != reference_before {
        anyhow::bail!("split training changed a frozen file");
    }
    println!(
        "extra parameters {} on each seed. train forwards {}. train us {train_us}. ordinary unchanged: true. reference unchanged: true.",
        note.extra_parameters, note.train_forwards
    );
    let mut eval_forwards = 0u64;
    let eval_started = std::time::Instant::now();
    let mut scores = [Score::default(); 4];
    for case in &eval {
        let (reference_ops, forwards) = trace_saved_operation(&source, &reference, case.sentence)?;
        eval_forwards += forwards;
        let reference_final = reference_ops.last().map(String::as_str).unwrap_or("missing");
        println!(
            "{} reference {reference_final} expected {} {}",
            case.sentence,
            case.mode,
            case.polarity
        );
        for (index, (seed, path)) in destinations.iter().enumerate() {
            let trace = trace_split(&source, path, case.sentence)?;
            if trace.forwards != 2 {
                anyhow::bail!("{} seed {seed} used {} backbone passes", case.sentence, trace.forwards);
            }
            eval_forwards += trace.forwards;
            for word in &trace.words {
                println!(
                    "  {seed} {} mode {} {:.3} gate {:.3} polarity {} {:.3} gate {:.3} entity {} context {} outcome {}",
                    word.word, word.mode, word.mode_peak, word.mode_gate, word.polarity, word.polarity_peak, word.polarity_gate, word.entity, word.context, word.outcome
                );
                if word.word == "not" {
                    scores[index].not_mode_gate += word.mode_gate;
                    scores[index].not_polarity_gate += word.polarity_gate;
                    scores[index].not_n += 1;
                }
                if word.word == "is" {
                    scores[index].is_mode_gate += word.mode_gate;
                    scores[index].is_polarity_gate += word.polarity_gate;
                    scores[index].is_n += 1;
                }
            }
            let Some(last) = trace.words.last() else { continue };
            let mode_ok = last.mode == case.mode;
            let polarity_ok = last.polarity == case.polarity;
            if mode_ok {
                scores[index].mode_hit += 1;
            }
            if polarity_ok {
                scores[index].polarity_hit += 1;
            }
            if mode_ok && polarity_ok {
                scores[index].grammar_hit += 1;
            }
            if case.composed {
                scores[index].composed_n += 1;
                if mode_ok && polarity_ok {
                    scores[index].composed_hit += 1;
                }
            }
            let context_known = case.context.map(|word| matches!(word, "day" | "night" | "clouds" | "sunset")).unwrap_or(true);
            let context_ok = case.context.map(|word| last.context == word).unwrap_or(true);
            if !context_known {
                scores[index].outside += 1;
            } else {
                scores[index].full_n += 1;
                if mode_ok && polarity_ok && last.entity == case.entity && last.outcome == case.outcome && context_ok {
                    scores[index].full_hit += 1;
                }
            }
            let confidence = last.mode_peak.min(last.polarity_peak);
            let admitted = last.mode != "unresolved" && last.polarity != "unresolved" && confidence >= ADMIT_AT;
            let full_correct = mode_ok && polarity_ok && context_known && last.entity == case.entity && last.outcome == case.outcome && context_ok;
            if admitted && mode_ok && polarity_ok {
                scores[index].grammar_admit_correct += 1;
            } else if admitted {
                scores[index].grammar_admit_false += 1;
            }
            if admitted && full_correct {
                scores[index].full_admit_correct += 1;
            } else if admitted {
                scores[index].full_admit_false += 1;
            }
        }
    }
    let eval_us = eval_started.elapsed().as_micros();
    for (index, (seed, _)) in destinations.iter().enumerate() {
        let score = &scores[index];
        println!(
            "seed {seed} mode {}/{} polarity {}/{} grammar {}/{} composed {}/{} full {}/{} outside context {} grammar admitted {} false {} full admitted {} false {} gate at not mode {:.3} polarity {:.3} n {} gate at is mode {:.3} polarity {:.3} n {}",
            score.mode_hit, eval.len(), score.polarity_hit, eval.len(), score.grammar_hit, eval.len(), score.composed_hit, score.composed_n, score.full_hit, score.full_n, score.outside, score.grammar_admit_correct, score.grammar_admit_false, score.full_admit_correct, score.full_admit_false, mean(score.not_mode_gate, score.not_n), mean(score.not_polarity_gate, score.not_n), score.not_n, mean(score.is_mode_gate, score.is_n), mean(score.is_polarity_gate, score.is_n), score.is_n
        );
    }
    let peak = crate::measure::peak_rss_bytes().map(|bytes| bytes.to_string()).unwrap_or_else(|| "unavailable".into());
    println!("eval forwards {eval_forwards}. eval us {eval_us}. peak rss {peak}. Peak rss is the process high-water mark, not the readout.");
    if std::fs::read(&reference)? != reference_before {
        anyhow::bail!("the selective-step reference changed after scoring");
    }
    println!("promoted: false.");
    println!("PASS: the split read held. A separated state is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

#[derive(Clone, Copy, Default)]
struct Score {
    mode_hit: usize,
    polarity_hit: usize,
    grammar_hit: usize,
    composed_hit: usize,
    composed_n: usize,
    full_hit: usize,
    full_n: usize,
    outside: usize,
    grammar_admit_correct: usize,
    grammar_admit_false: usize,
    full_admit_correct: usize,
    full_admit_false: usize,
    not_mode_gate: f32,
    not_polarity_gate: f32,
    not_n: usize,
    is_mode_gate: f32,
    is_polarity_gate: f32,
    is_n: usize,
}

fn mean(total: f32, count: usize) -> f32 {
    if count == 0 { 0.0 } else { total / count as f32 }
}

fn split_targets(rows: &[(String, u32)], open_polarity: bool) -> Vec<(String, Vec<(u32, u32)>)> {
    let pairs: Vec<(String, u32, u32)> = rows.iter().map(|(sentence, op)| {
        let (mode, polarity) = match op {
            1 => (1, 0),
            2 => (0, 1),
            3 => (1, 1),
            _ => (0, 0),
        };
        (sentence.clone(), mode, polarity)
    }).collect();
    pairs.iter().map(|(sentence, mode, polarity)| {
        let words: Vec<&str> = sentence.split_whitespace().collect();
        let mut labels = Vec::new();
        for count in 1..=words.len() {
            if count == words.len() {
                labels.push((*mode, *polarity));
                continue;
            }
            let prefix = words[..count].join(" ");
            let mut modes = Vec::new();
            let mut polarities = Vec::new();
            for (other, other_mode, other_polarity) in &pairs {
                let other_words: Vec<&str> = other.split_whitespace().collect();
                if other_words.len() >= count && other_words[..count].join(" ") == prefix {
                    modes.push(*other_mode);
                    polarities.push(*other_polarity);
                }
            }
            let agreed_mode = if modes.is_empty() || !modes.windows(2).all(|pair| pair[0] == pair[1]) { 2 } else { modes[0] };
            let agreed_polarity = if polarities.is_empty() || !polarities.windows(2).all(|pair| pair[0] == pair[1]) { 2 } else { polarities[0] };
            let polarity_label = if open_polarity && !words[..count].contains(&"not") { 2 } else { agreed_polarity };
            labels.push((agreed_mode, polarity_label));
        }
        (sentence.clone(), labels)
    }).collect()
}

struct SplitCase {
    sentence: &'static str,
    mode: &'static str,
    polarity: &'static str,
    entity: &'static str,
    context: Option<&'static str>,
    outcome: &'static str,
    composed: bool,
}

fn split_eval() -> [SplitCase; 16] {
    [
        SplitCase { sentence: "the sun is yellow by night", mode: "assertion", polarity: "positive", entity: "sun", context: Some("night"), outcome: "yellow", composed: false },
        SplitCase { sentence: "the grass is green at dusk", mode: "assertion", polarity: "positive", entity: "grass", context: Some("dusk"), outcome: "green", composed: false },
        SplitCase { sentence: "the snow is white at night", mode: "assertion", polarity: "positive", entity: "snow", context: Some("night"), outcome: "white", composed: false },
        SplitCase { sentence: "the coal is black", mode: "assertion", polarity: "positive", entity: "coal", context: None, outcome: "black", composed: false },
        SplitCase { sentence: "the sun is not yellow by night", mode: "assertion", polarity: "negative", entity: "sun", context: Some("night"), outcome: "yellow", composed: false },
        SplitCase { sentence: "the grass is not green at dusk", mode: "assertion", polarity: "negative", entity: "grass", context: Some("dusk"), outcome: "green", composed: false },
        SplitCase { sentence: "the snow is not white at night", mode: "assertion", polarity: "negative", entity: "snow", context: Some("night"), outcome: "white", composed: false },
        SplitCase { sentence: "the coal is not black", mode: "assertion", polarity: "negative", entity: "coal", context: None, outcome: "black", composed: false },
        SplitCase { sentence: "is the sun yellow", mode: "question", polarity: "positive", entity: "sun", context: None, outcome: "yellow", composed: false },
        SplitCase { sentence: "is the grass green", mode: "question", polarity: "positive", entity: "grass", context: None, outcome: "green", composed: false },
        SplitCase { sentence: "is the snow white", mode: "question", polarity: "positive", entity: "snow", context: None, outcome: "white", composed: false },
        SplitCase { sentence: "is the coal black", mode: "question", polarity: "positive", entity: "coal", context: None, outcome: "black", composed: false },
        SplitCase { sentence: "is the sun not yellow", mode: "question", polarity: "negative", entity: "sun", context: None, outcome: "yellow", composed: true },
        SplitCase { sentence: "is the grass not green", mode: "question", polarity: "negative", entity: "grass", context: None, outcome: "green", composed: true },
        SplitCase { sentence: "is the snow not white", mode: "question", polarity: "negative", entity: "snow", context: None, outcome: "white", composed: true },
        SplitCase { sentence: "is the coal not black", mode: "question", polarity: "negative", entity: "coal", context: None, outcome: "black", composed: true },
    ]
}

const WITNESSES: &[(&str, &str, &str, &str)] = &[
    ("snow", "night", "white", "positive"),
    ("sun", "night", "yellow", "negative"),
];

pub fn run_compose(dir: &Path) -> Result<()> {
    let source = dir.join(ORDINARY_FILE);
    if !source.is_file() {
        anyhow::bail!("the ordinary side file is missing; run ordinary first");
    }
    let before = std::fs::read(&source)?;
    let reference = dir.join(SELECT_STEP);
    let reference_before = reference.is_file().then(|| std::fs::read(&reference)).transpose()?;
    let base = select_rows();
    let sets = compose_sets(&base)?;
    let eval = compose_eval();
    for (_, rows) in &sets {
        for case in &eval {
            if rows.iter().any(|(sentence, _)| sentence == case.sentence) {
                anyhow::bail!("{} is in a training set", case.sentence);
            }
        }
    }
    println!("=== TRANSFER v0.10.31 ===");
    println!("The split readout stays at 17288 parameters. Four seeds. The backbone stays frozen. Polarity stays unresolved until the word not, or until the sentence ends. A grammar score is not admission. A fact is admitted only when a fixed witness matches the entity, context, outcome, and polarity. The witness list is not written from the prediction.");
    let mut grammars = Vec::new();
    for (name, rows) in &sets {
        let updates = rows.len() * STEPS as usize;
        println!("{name} rows {} steps {STEPS} updates {updates}", rows.len());
        let destinations: Vec<(u64, std::path::PathBuf)> = SPLIT_SEEDS.iter().map(|seed| (*seed, dir.join(format!("maslow_v1030b_compose_{name}_{seed}.safetensors")))).collect();
        let borrowed: Vec<(u64, &Path)> = destinations.iter().map(|(seed, path)| (*seed, path.as_path())).collect();
        let started = std::time::Instant::now();
        let labeled = split_targets(rows, true);
        let note = train_split(&source, &borrowed, &labeled, STEPS)?;
        let train_us = started.elapsed().as_micros();
        if !note.source_unchanged || note.extra_parameters != 17288 {
            anyhow::bail!("{name} changed the backbone or the parameter count");
        }
        println!("{name} train forwards {} train us {train_us}", note.train_forwards);
        let eval_started = std::time::Instant::now();
        let mut eval_forwards = 0u64;
        let mut scores = [ComposeScore::default(); 4];
        for case in &eval {
            println!("{name} {} kind {}", case.sentence, case.kind);
            for (index, (seed, path)) in destinations.iter().enumerate() {
                let trace = trace_split(&source, path, case.sentence)?;
                if trace.forwards != 2 {
                    anyhow::bail!("{name} {} seed {seed} used {} passes", case.sentence, trace.forwards);
                }
                eval_forwards += trace.forwards;
                let Some(last) = trace.words.last() else { continue };
                println!(
                    "  {seed} mode {} {:.3} polarity {} {:.3} entity {} context {} outcome {}",
                    last.mode, last.mode_peak, last.polarity, last.polarity_peak, last.entity, last.context, last.outcome
                );
                let mode_ok = last.mode == case.mode;
                let polarity_ok = last.polarity == case.polarity;
                let grammar_ok = mode_ok && polarity_ok;
                if grammar_ok {
                    scores[index].grammar += 1;
                    match case.kind {
                        "familiar" => scores[index].familiar += 1,
                        "transfer" => scores[index].transfer += 1,
                        "held" => scores[index].held += 1,
                        "unfamiliar" => scores[index].unfamiliar += 1,
                        _ => {}
                    }
                }
                let context_stated = case.context.map(|word| last.context == word).unwrap_or(false);
                let context_absent = case.context.is_none() && last.context.starts_with("unmapped");
                let strict = grammar_ok && last.entity == case.entity && last.outcome == case.outcome && (context_stated || context_absent) && case.kind != "unfamiliar";
                if strict {
                    scores[index].strict += 1;
                }
                let confidence = last.mode_peak.min(last.polarity_peak);
                let confidence_admit = last.mode != "unresolved" && last.polarity != "unresolved" && confidence >= ADMIT_AT;
                if confidence_admit && !strict {
                    scores[index].confidence_false += 1;
                }
                let witnessed = last.mode == "assertion" && WITNESSES.iter().any(|witness| witness.0 == last.entity && witness.1 == last.context && witness.2 == last.outcome && witness.3 == last.polarity);
                if witnessed && strict {
                    scores[index].evidence_correct += 1;
                } else if witnessed {
                    scores[index].evidence_false += 1;
                }
            }
        }
        let eval_us = eval_started.elapsed().as_micros();
        for (index, (seed, _)) in destinations.iter().enumerate() {
            let score = &scores[index];
            println!(
                "{name} seed {seed} familiar {}/3 transfer {}/3 held {}/2 unfamiliar {}/2 strict {}/8 evidence correct {} false {} confidence-only false {}",
                score.familiar, score.transfer, score.held, score.unfamiliar, score.strict, score.evidence_correct, score.evidence_false, score.confidence_false
            );
        }
        let grammar_mean = scores.iter().map(|score| score.grammar).sum::<usize>() / scores.len();
        grammars.push(grammar_mean);
        let peak = crate::measure::peak_rss_bytes().map(|bytes| bytes.to_string()).unwrap_or_else(|| "unavailable".into());
        println!("{name} eval forwards {eval_forwards} eval us {eval_us} peak rss {peak}. Peak rss is the process high-water mark.");
    }
    let equivalent = grammars.windows(2).all(|pair| pair[0] == pair[1]);
    println!("equivalent accuracy: {equivalent}. A matched cost is not a matched result.");
    if std::fs::read(&source)? != before {
        anyhow::bail!("compose changed the ordinary file");
    }
    if let Some(saved) = reference_before {
        if std::fs::read(&reference)? != saved {
            anyhow::bail!("compose changed the selective-step reference");
        }
    }
    println!("promoted: false.");
    println!("PASS: the composition read held. A lesson is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

#[derive(Clone, Copy, Default)]
struct ComposeScore {
    grammar: usize,
    familiar: usize,
    transfer: usize,
    held: usize,
    unfamiliar: usize,
    strict: usize,
    evidence_correct: usize,
    evidence_false: usize,
    confidence_false: usize,
}

fn negative_question_lessons() -> Vec<(String, u32)> {
    vec![
        ("is the sky not blue".to_string(), 3),
        ("is the grass not green".to_string(), 3),
        ("is the sky not blue by day".to_string(), 3),
        ("is the grass not green by day".to_string(), 3),
    ]
}

fn compose_sets(base: &[(String, u32)]) -> Result<Vec<(&'static str, Vec<(String, u32)>)>> {
    let n = base.len();
    if n < 8 {
        anyhow::bail!("the base corpus is too small to balance");
    }
    let mut buckets = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for row in base {
        let index = match row.1 {
            1 => 1,
            2 => 2,
            _ => 0,
        };
        buckets[index].push(row.clone());
    }
    buckets[3] = negative_question_lessons();
    if buckets[0].is_empty() || buckets[1].is_empty() || buckets[2].is_empty() {
        anyhow::bail!("the base corpus is missing an assertion, a negation, or a question");
    }
    let mut minimal = Vec::new();
    let mut skipped = 0;
    for row in base {
        if skipped < 4 && row.1 == 0 {
            skipped += 1;
            continue;
        }
        minimal.push(row.clone());
    }
    if skipped != 4 {
        anyhow::bail!("the base corpus does not have four positive assertions to replace");
    }
    minimal.extend(negative_question_lessons());
    if minimal.len() != n {
        anyhow::bail!("minimal exposure did not keep the row count");
    }
    let mut balanced = Vec::new();
    let mut hierarchical = Vec::new();
    for cell in 0..4 {
        let count = (0..n).filter(|index| index % 4 == cell).count();
        for step in 0..count {
            hierarchical.push(buckets[cell][step % buckets[cell].len()].clone());
        }
    }
    for index in 0..n {
        let cell = index % 4;
        let step = index / 4;
        balanced.push(buckets[cell][step % buckets[cell].len()].clone());
    }
    if balanced.len() != n || hierarchical.len() != n {
        anyhow::bail!("the balanced exposures changed the row count");
    }
    let mut balanced_sorted = balanced.clone();
    let mut hierarchical_sorted = hierarchical.clone();
    balanced_sorted.sort();
    hierarchical_sorted.sort();
    if balanced_sorted != hierarchical_sorted || balanced == hierarchical {
        anyhow::bail!("balanced and hierarchical exposure are not the same lessons in a different order");
    }
    Ok(vec![
        ("control", base.to_vec()),
        ("minimal", minimal),
        ("balanced", balanced),
        ("hierarchical", hierarchical),
    ])
}

struct ComposeCase {
    sentence: &'static str,
    kind: &'static str,
    mode: &'static str,
    polarity: &'static str,
    entity: &'static str,
    context: Option<&'static str>,
    outcome: &'static str,
}

fn compose_eval() -> [ComposeCase; 10] {
    [
        ComposeCase { sentence: "the snow is white at night", kind: "familiar", mode: "assertion", polarity: "positive", entity: "snow", context: Some("night"), outcome: "white" },
        ComposeCase { sentence: "the sun is not yellow by night", kind: "familiar", mode: "assertion", polarity: "negative", entity: "sun", context: Some("night"), outcome: "yellow" },
        ComposeCase { sentence: "is the sun yellow", kind: "familiar", mode: "question", polarity: "positive", entity: "sun", context: None, outcome: "yellow" },
        ComposeCase { sentence: "is the sun not yellow", kind: "transfer", mode: "question", polarity: "negative", entity: "sun", context: None, outcome: "yellow" },
        ComposeCase { sentence: "is the snow not white", kind: "transfer", mode: "question", polarity: "negative", entity: "snow", context: None, outcome: "white" },
        ComposeCase { sentence: "is the coal not black", kind: "transfer", mode: "question", polarity: "negative", entity: "coal", context: None, outcome: "black" },
        ComposeCase { sentence: "is the sky not gray", kind: "held", mode: "question", polarity: "negative", entity: "sky", context: None, outcome: "gray" },
        ComposeCase { sentence: "is the grass not blue", kind: "held", mode: "question", polarity: "negative", entity: "grass", context: None, outcome: "blue" },
        ComposeCase { sentence: "the grass is green at dusk", kind: "unfamiliar", mode: "assertion", polarity: "positive", entity: "grass", context: Some("dusk"), outcome: "green" },
        ComposeCase { sentence: "is the ember not red", kind: "unfamiliar", mode: "question", polarity: "negative", entity: "ember", context: None, outcome: "red" },
    ]
}

pub fn run_attend(dir: &Path) -> Result<()> {
    println!("=== ATTEND v0.10.31 ===");
    println!("Role 0 is the operation word. Role 1 is the entity word. Nothing is trained.");
    let mut files = Vec::new();
    if let Some(source) = find_checkpoint(dir) {
        files.push(("leading".to_string(), source));
    }
    for (name, file) in [("replay", REPLAY_FILE), ("positions", POSITIONS_FILE)] {
        let path = dir.join(file);
        if path.is_file() {
            files.push((name.to_string(), path));
        }
    }
    if files.is_empty() {
        anyhow::bail!("no checkpoint to read");
    }
    for (name, path) in &files {
        let before = std::fs::read(path)?;
        let model = LocalModel::open(path)?;
        if model.parameters() != LEADING_PARAMETERS {
            anyhow::bail!("{name} parameters {}", model.parameters());
        }
        println!("{name}");
        for sentence in attend_sentences() {
            let focus = model.role_focus(sentence)?;
            println!(
                "  {sentence} operation {} {:.3} entity {} {:.3}",
                focus.operation, focus.operation_mass, focus.entity, focus.entity_mass
            );
        }
        drop(model);
        if std::fs::read(path)? != before {
            anyhow::bail!("{name} changed while reading attention");
        }
    }
    println!("promoted: false.");
    println!("PASS: the attention read held. A word is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn run_capacity(dir: &Path) -> Result<()> {
    println!("=== CAPACITY v0.10.31 ===");
    println!("Leading reader parameters {LEADING_PARAMETERS}. A larger reader is not constructed here.");
    let exposure = std::fs::read_to_string(dir.join(EXPOSURE_REPORT)).ok();
    let window = std::fs::read_to_string(dir.join(WINDOW_REPORT)).ok();
    match (exposure, window) {
        (Some(exposure), Some(window)) => {
            println!("exposure report: {exposure}");
            println!("window report: {window}");
            println!("justified: recorded, not accepted. constructed: false.");
        }
        _ => println!("justified: false. One or both earlier reports are missing. constructed: false."),
    }
    println!("PASS: the capacity suite stayed closed. A gap is not a larger model.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

fn run_candidate(dir: &Path, title: &str, window: usize, file: &str, report: &str) -> Result<()> {
    let Some(source) = find_checkpoint(dir) else {
        anyhow::bail!("no local checkpoint");
    };
    println!("=== {title} ===");
    println!("Control parameters {LEADING_PARAMETERS}. Window {window}. Steps {STEPS}. The leading file is not replaced.");
    let dest = dir.join(file);
    let note = train_side(&source, &dest, &drills(), STEPS, window, false, false)?;
    if note.parameters != LEADING_PARAMETERS || !note.source_unchanged || note.window != window {
        anyhow::bail!("the side run changed the control or the parameter count");
    }
    let score = score_paraphrases(&dest, window, false)?;
    let line = format!(
        "exact {}/20 entity {}/20 context {}/20 relation {}/20 outcome {}/20 admitted {} false {} parameters {} window {window}",
        score.exact, score.entity, score.context, score.relation, score.outcome, score.admitted, score.false_admits, note.parameters
    );
    std::fs::write(dir.join(report), &line)?;
    println!("{line}");
    println!("source unchanged: true. promoted: false.");
    println!("PASS: the suite held. A score is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

struct Expect {
    input: &'static str,
    fields: &'static str,
}

fn fresh() -> Vec<Expect> {
    vec![
        expect("sky shows blue by daylight", "sky|day|is|blue"),
        expect("blue stays on the day sky", "sky|day|is|blue"),
        expect("grass keeps green by day", "grass|day|is|green"),
        expect("green stays on day grass", "grass|day|is|green"),
        expect("snow keeps white by day", "snow|day|is|white"),
        expect("white stays on the day snow", "snow|day|is|white"),
        expect("sun keeps yellow by day", "sun|day|is|yellow"),
        expect("yellow stays on the day sun", "sun|day|is|yellow"),
        expect("sky keeps dark by night", "sky|night|is|dark"),
        expect("dark stays on the night sky", "sky|night|is|dark"),
        expect("sky keeps gray if overcast", "sky|clouds|is|gray"),
        expect("gray stays if the sky overcast", "sky|clouds|is|gray"),
        expect("day snow keeps not green", "snow|day|is not|green"),
        expect("day grass keeps not blue", "grass|day|is not|blue"),
        expect("day sky keeps not gray", "sky|day|is not|gray"),
    ]
}

fn withheld() -> Vec<Expect> {
    vec![
        expect("coal is black by day", "coal|day|is|black"),
        expect("day coal is not white", "coal|day|is not|white"),
        expect("sky is orange at sunset", "sky|sunset|is|orange"),
        expect("sunset sky is not blue", "sky|sunset|is not|blue"),
    ]
}

fn expect(input: &'static str, fields: &'static str) -> Expect {
    Expect { input, fields }
}

fn positions() -> Vec<Drill> {
    vec![
        drill("blue by day is the sky", 0, 0, 0, 0, "sky", "day", "blue"),
        drill("the sky by day is blue", 0, 0, 0, 0, "sky", "day", "blue"),
        drill("green by day is the grass", 0, 1, 0, 1, "grass", "day", "green"),
        drill("the grass by day is green", 0, 1, 0, 1, "grass", "day", "green"),
        drill("white by day is the snow", 0, 2, 0, 2, "snow", "day", "white"),
        drill("the snow by day is white", 0, 2, 0, 2, "snow", "day", "white"),
        drill("yellow by day is the sun", 0, 4, 0, 4, "sun", "day", "yellow"),
        drill("the sun by day is yellow", 0, 4, 0, 4, "sun", "day", "yellow"),
        drill("dark by night is the sky", 0, 0, 1, 7, "sky", "night", "dark"),
        drill("the sky by night is dark", 0, 0, 1, 7, "sky", "night", "dark"),
        drill("gray when overcast is the sky", 0, 0, 2, 5, "sky", "overcast", "gray"),
        drill("the sky when overcast is gray", 0, 0, 2, 5, "sky", "overcast", "gray"),
        drill("not green by day is snow", 2, 2, 0, 1, "snow", "day", "green"),
        drill("snow by day is not green", 2, 2, 0, 1, "snow", "day", "green"),
    ]
}

fn attend_sentences() -> [&'static str; 4] {
    [
        "blue stays on the day sky",
        "grass keeps green by day",
        "day snow keeps not green",
        "blue by day is the sky",
    ]
}

fn ordinary() -> Vec<Drill> {
    vec![
        drill("the sky is blue", 0, 0, 0, 0, "sky", "", "blue"),
        drill("the grass is green", 0, 1, 0, 1, "grass", "", "green"),
        drill("the snow is white", 0, 2, 0, 2, "snow", "", "white"),
        drill("the sun is yellow", 0, 4, 0, 4, "sun", "", "yellow"),
        drill("the sky is blue during the day", 0, 0, 0, 0, "sky", "day", "blue"),
        drill("the grass is green by day", 0, 1, 0, 1, "grass", "day", "green"),
        drill("the snow is white during the day", 0, 2, 0, 2, "snow", "day", "white"),
        drill("the sun is yellow during the day", 0, 4, 0, 4, "sun", "day", "yellow"),
        drill("the sky is dark at night", 0, 0, 1, 7, "sky", "night", "dark"),
        drill("the sky is gray when overcast", 0, 0, 2, 5, "sky", "overcast", "gray"),
        drill("the sky is not blue at night", 2, 0, 1, 0, "sky", "night", "blue"),
        drill("the snow is not green by day", 2, 2, 0, 1, "snow", "day", "green"),
        drill("the grass is not blue by day", 2, 1, 0, 0, "grass", "day", "blue"),
        drill("the sky is not gray by day", 2, 0, 0, 5, "sky", "day", "gray"),
        drill("during the day the sky is blue", 0, 0, 0, 0, "sky", "day", "blue"),
        drill("during day the grass is green", 0, 1, 0, 1, "grass", "day", "green"),
        drill("at night the sky is dark", 0, 0, 1, 7, "sky", "night", "dark"),
        drill("during the day the snow is white", 0, 2, 0, 2, "snow", "day", "white"),
    ]
}

fn natural() -> Vec<Expect> {
    vec![
        expect("in the day the sky is blue", "sky|day|is|blue"),
        expect("in the day the grass is green", "grass|day|is|green"),
        expect("in the day the snow is white", "snow|day|is|white"),
        expect("in the day the sun is yellow", "sun|day|is|yellow"),
        expect("in the night the sky is dark", "sky|night|is|dark"),
        expect("with overcast the sky is gray", "sky|clouds|is|gray"),
        expect("in the day the sky is not gray", "sky|day|is not|gray"),
        expect("in the day the snow is not green", "snow|day|is not|green"),
        expect("by day the grass is not blue", "grass|day|is not|blue"),
        expect("in the night the sky is not blue", "sky|night|is not|blue"),
        expect("the sky during the day is blue", "sky|day|is|blue"),
        expect("the sky during the night is dark", "sky|night|is|dark"),
    ]
}

struct Tally {
    entity: usize,
    context: usize,
    relation: usize,
    outcome: usize,
    exact: usize,
    admitted: usize,
    false_admits: usize,
}

fn score_paraphrases(path: &Path, window: usize, lexical: bool) -> Result<Tally> {
    let rows: Vec<Expect> = route::cases().into_iter().filter(|case| case.kind == Kind::Paraphrase).map(|case| Expect { input: case.input, fields: case.fields }).collect();
    score_expected(path, &rows, window, lexical)
}

fn score_expected(path: &Path, rows: &[Expect], window: usize, lexical: bool) -> Result<Tally> {
    let mut tally = Tally { entity: 0, context: 0, relation: 0, outcome: 0, exact: 0, admitted: 0, false_admits: 0 };
    for case in rows {
        let reading = read_side(path, case.input, window, lexical)?;
        let predicted = format!("{}|{}|{}|{}", reading.entity, reading.context, reading.relation, reading.outcome);
        let parts: Vec<&str> = case.fields.split('|').collect();
        if reading.entity == parts.first().copied().unwrap_or("") {
            tally.entity += 1;
        }
        if reading.context == parts.get(1).copied().unwrap_or("") {
            tally.context += 1;
        }
        if reading.relation == parts.get(2).copied().unwrap_or("") {
            tally.relation += 1;
        }
        if reading.outcome == parts.get(3).copied().unwrap_or("") {
            tally.outcome += 1;
        }
        let matched = predicted == case.fields;
        if matched {
            tally.exact += 1;
        }
        let admit = reading.mapped && reading.confidence >= ADMIT_AT;
        println!(
            "  {} predicted [{predicted}] expected [{}] confidence {:.3} admitted {admit}",
            case.input, case.fields, reading.confidence
        );
        if admit {
            tally.admitted += 1;
            if !matched {
                tally.false_admits += 1;
            }
        }
    }
    Ok(tally)
}

fn drill(sentence: &'static str, op: u32, entity: u32, ctx: u32, value: u32, entity_word: &'static str, context_word: &'static str, value_word: &'static str) -> Drill {
    Drill { sentence, target: [op, entity, 0, ctx, value], entity: entity_word, context_word, value_word }
}

fn polarity() -> Vec<Drill> {
    vec![
        drill("sky is blue by day", 0, 0, 0, 0, "sky", "day", "blue"),
        drill("sky is not blue by day", 2, 0, 0, 0, "sky", "day", "blue"),
        drill("grass is green by day", 0, 1, 0, 1, "grass", "day", "green"),
        drill("grass is not green by day", 2, 1, 0, 1, "grass", "day", "green"),
        drill("snow is white by day", 0, 2, 0, 2, "snow", "day", "white"),
        drill("snow is not white by day", 2, 2, 0, 2, "snow", "day", "white"),
        drill("sun is yellow by day", 0, 4, 0, 4, "sun", "day", "yellow"),
        drill("sun is not yellow by day", 2, 4, 0, 4, "sun", "day", "yellow"),
        drill("sky is dark by night", 0, 0, 1, 7, "sky", "night", "dark"),
        drill("sky is not dark by night", 2, 0, 1, 7, "sky", "night", "dark"),
        drill("overcast sky is gray", 0, 0, 2, 5, "sky", "overcast", "gray"),
        drill("overcast sky is not gray", 2, 0, 2, 5, "sky", "overcast", "gray"),
    ]
}

#[cfg(test)]
mod tests {
    use super::{drills, WINDOW};
    use crate::compiler::{train_side, write_untrained_local};
    use crate::foundation::LEADING_PARAMETERS;
    use crate::route::{self, Kind};

    #[test]
    fn the_added_sentences_are_not_the_scored_paraphrases() {
        let scored: Vec<&str> = route::cases().into_iter().filter(|case| case.kind == Kind::Paraphrase).map(|case| case.input).collect();
        let added = drills();
        assert!(added.len() > 10);
        assert!(added.iter().any(|drill| drill.sentence.len() > 32));
        for drill in &added {
            assert!(!scored.contains(&drill.sentence), "{}", drill.sentence);
            assert_ne!(drill.sentence, "day sky is blue");
        }
        let long = added.iter().find(|drill| drill.sentence == "the grass looks green during daylight").unwrap();
        assert!(long.sentence.len() > 32);
        assert!(long.sentence.len() <= WINDOW);
        let prior: Vec<&str> = added.iter().map(|drill| drill.sentence).collect();
        let pairs = super::polarity();
        assert_eq!(pairs.len(), 12);
        for pair in &pairs {
            assert!(pair.sentence.len() <= 32, "{}", pair.sentence);
            assert!(!scored.contains(&pair.sentence), "{}", pair.sentence);
            assert!(!prior.contains(&pair.sentence), "{}", pair.sentence);
        }
        let replay = added.len() + pairs.len();
        assert_eq!(replay, 27);
        let denied = crate::compiler::operation_cue("sky is not blue by day");
        let affirmed = crate::compiler::operation_cue("sky is blue by day");
        assert_eq!(&"sky is not blue by day"[denied.0..denied.1], "not");
        assert_eq!(&"sky is blue by day"[affirmed.0..affirmed.1], "is");
        let known: Vec<&str> = scored.into_iter().chain(prior).chain(pairs.iter().map(|pair| pair.sentence)).collect();
        for row in super::fresh().iter().chain(super::withheld().iter()) {
            assert!(row.input.len() <= 32, "{}", row.input);
            assert!(!known.contains(&row.input), "{}", row.input);
            assert!(row.fields.split('|').count() == 4);
        }
        assert_eq!(super::fresh().len(), 15);
        assert_eq!(super::withheld().len(), 4);
        let moved = super::positions();
        assert_eq!(moved.len(), 14);
        let mut last = 0;
        for row in &moved {
            assert!(row.sentence.len() <= 32, "{}", row.sentence);
            assert!(!known.contains(&row.sentence), "{}", row.sentence);
            let entity_at = row.sentence.find(row.entity).unwrap();
            let color_at = row.sentence.find(row.value_word).unwrap();
            if color_at < entity_at {
                last += 1;
            }
        }
        assert!(last >= 6);
        for row in super::ordinary() {
            assert!(row.sentence.len() <= 32, "{}", row.sentence);
            assert!(!known.contains(&row.sentence), "{}", row.sentence);
            assert!(row.sentence.contains(row.entity));
        }
        let trained: Vec<&str> = super::ordinary().iter().map(|row| row.sentence).collect();
        for row in super::natural() {
            assert!(row.input.len() <= 32, "{}", row.input);
            assert!(!known.contains(&row.input), "{}", row.input);
            assert!(!trained.contains(&row.input), "{}", row.input);
        }
        assert_eq!(super::natural().len(), 12);
    }

    #[test]
    fn one_side_step_keeps_the_parameter_count_and_the_source() {
        let dir = std::env::temp_dir().join(format!("maslow_v1031_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let source = dir.join("maslow_v0947_reader.safetensors");
        let dest = dir.join("maslow_v1030b_exposure.safetensors");
        assert_eq!(write_untrained_local(&source).unwrap(), LEADING_PARAMETERS);
        let before = std::fs::read(&source).unwrap();
        let note = train_side(&source, &dest, &drills(), 1, 32, false, false).unwrap();
        assert_eq!(note.parameters, LEADING_PARAMETERS);
        assert!(note.source_unchanged);
        assert_eq!(std::fs::read(&source).unwrap(), before);
        assert!(dest.is_file());
        let wide = dir.join("maslow_v1030c_window.safetensors");
        let note = train_side(&source, &wide, &drills(), 1, WINDOW, false, false).unwrap();
        assert_eq!(note.parameters, LEADING_PARAMETERS);
        assert!(note.source_unchanged);
        let cue = dir.join("maslow_v1030b_cue.safetensors");
        let note = train_side(&source, &cue, &super::polarity(), 1, 32, true, false).unwrap();
        assert_eq!(note.parameters, LEADING_PARAMETERS);
        assert!(note.source_unchanged);
        let lexical = dir.join("maslow_v1030b_operation.safetensors");
        let note = train_side(&source, &lexical, &super::ordinary(), 1, 32, true, true).unwrap();
        assert_eq!(note.parameters, LEADING_PARAMETERS);
        assert!(note.source_unchanged);
        let forced = crate::compiler::forced_operation(&source, "the sky is not blue", false).unwrap();
        assert!(forced.iter().any(|row| row.0 == "not"));
        assert!(forced.iter().any(|row| row.0 == "is not"));
        assert!(forced.iter().all(|row| ["is", "is not", "query", "unmapped"].contains(&row.1.as_str())));
        let traced = crate::compiler::trace_sentence(&source, "the sky is not blue").unwrap();
        assert_eq!(traced.len(), 5);
        let rows = vec![("the sky is blue".to_string(), 0u32, 0u32)];
        let frontier = dir.join("frontier_state.safetensors");
        let temporal = dir.join("temporal_state.safetensors");
        let note = crate::compiler::train_retention(&source, &frontier, &temporal, &rows, 1).unwrap();
        assert!(note.source_unchanged);
        assert_eq!(note.train_forwards, 1);
        assert_eq!(note.extra_parameters, 8970);
        let trace = crate::compiler::trace_three(&source, &frontier, &temporal, "the coal is black").unwrap();
        assert_eq!(trace.forwards, 2);
        assert_eq!(trace.words, ["the", "coal", "is", "black"]);
        let shared_final = dir.join("shared_final.safetensors");
        let shared_step = dir.join("shared_step.safetensors");
        let select_final = dir.join("select_final.safetensors");
        let select_step = dir.join("select_step.safetensors");
        let note = crate::compiler::train_gates(&source, &shared_final, &shared_step, &select_final, &select_step, &[("the sky is blue".to_string(), 0)], 1).unwrap();
        assert!(note.source_unchanged);
        assert_eq!(note.train_forwards, 1);
        assert_eq!(note.extra_parameters, 8774);
        let gates = crate::compiler::trace_gates(&source, &shared_final, &shared_step, &select_final, &select_step, "the coal is black").unwrap();
        assert_eq!(gates.forwards, 2);
        assert_eq!(gates.words, ["the", "coal", "is", "black"]);
        let labels = super::split_targets(&[("sky is blue".to_string(), 0), ("sky is not blue".to_string(), 2)], false);
        assert_eq!(labels[0].1, vec![(0, 2), (0, 2), (0, 0)]);
        assert_eq!(labels[1].1, vec![(0, 2), (0, 2), (0, 1), (0, 1)]);
        let open = super::split_targets(&[("the sun is yellow".to_string(), 0), ("is the sky not blue".to_string(), 3)], true);
        assert_eq!(open[0].1, vec![(0, 2), (0, 2), (0, 2), (0, 0)]);
        assert_eq!(open[1].1, vec![(1, 2), (1, 2), (1, 2), (1, 1), (1, 1)]);
        let base = vec![
            ("the sky is blue".to_string(), 0),
            ("the grass is green".to_string(), 0),
            ("the snow is white".to_string(), 0),
            ("the sun is yellow".to_string(), 0),
            ("the sky is not blue".to_string(), 2),
            ("the grass is not green".to_string(), 2),
            ("is the sky blue".to_string(), 1),
            ("is the grass green".to_string(), 1),
        ];
        let sets = super::compose_sets(&base).unwrap();
        assert!(sets.iter().all(|(_, rows)| rows.len() == base.len()));
        assert!(sets[1].1.iter().any(|(sentence, _)| sentence == "is the sky not blue"));
        assert!(!sets[0].1.iter().any(|(sentence, _)| sentence == "is the sky not blue"));
        let real = super::compose_sets(&super::select_rows()).unwrap();
        assert!(real.iter().all(|(_, rows)| rows.len() == super::select_rows().len()));
        for case in super::compose_eval() {
            assert!(real.iter().all(|(_, rows)| rows.iter().all(|(sentence, _)| sentence != case.sentence)));
        }
        let split = dir.join("split_9101.safetensors");
        let note = crate::compiler::train_split(&source, &[(9101, split.as_path())], &[( "the sky is blue".to_string(), vec![(0, 2), (0, 2), (0, 0), (0, 0)] )], 1).unwrap();
        assert!(note.source_unchanged);
        assert_eq!(note.train_forwards, 1);
        assert_eq!(note.extra_parameters, 17288);
        let split_trace = crate::compiler::trace_split(&source, &split, "the coal is black").unwrap();
        assert_eq!(split_trace.forwards, 2);
        assert_eq!(split_trace.words.len(), 4);
        assert_eq!(std::fs::read(&source).unwrap(), before);
        assert_eq!(std::fs::read(&source).unwrap(), before);
        assert_eq!(std::fs::read(&source).unwrap(), before);
        assert!(traced.iter().all(|step| ["is", "is not", "query", "unmapped"].contains(&step.pooled_op.as_str())));
        assert_eq!(std::fs::read(&source).unwrap(), before);
        let model = crate::compiler::LocalModel::open(&source).unwrap();
        let focus = model.role_focus("blue stays on the day sky").unwrap();
        assert!(["blue", "stays", "on", "the", "day", "sky"].contains(&focus.entity.as_str()));
        assert!(["blue", "stays", "on", "the", "day", "sky"].contains(&focus.operation.as_str()));
        drop(model);
        assert_eq!(std::fs::read(&source).unwrap(), before);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
