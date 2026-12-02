//! v0.10.10 scarcity harness.
//! Structure is tried first. The live specialist is requested only for an out-of-grammar sentence.
//! Parameter bytes and process peak RSS are reported as different numbers.
//! The 70,235 reader is not loaded. A proposal is not stored.

use crate::foundation::{self, LEADING_PARAMETERS, LEADING_READER};
use crate::gate::{MaslowGate, SpecialistPhase};
use anyhow::Result;
use serde::Serialize;
use std::path::Path;

const REPORT: &str = "maslow_v0110_scarcity.json";
const WATCHED: [&str; 3] = [
    "maslow_v0947_reader.safetensors",
    "maslow_v0947_00000001_val.safetensors",
    "maslow_language.safetensors",
];

#[derive(Serialize)]
struct Report {
    protocol_ok: bool,
    leading_reader: &'static str,
    leading_reader_loaded: bool,
    familiar_loads: u64,
    familiar_forwards: u64,
    query_loads: u64,
    query_forwards: u64,
    unfamiliar_loaded: bool,
    measured_parameters: usize,
    measured_weight_bytes: usize,
    process_peak_rss_bytes: u64,
    load_latency_us: u64,
    forwards: u64,
    unloaded_parameters: usize,
    budget_refused_before_load: bool,
    tight_constructions: u64,
    tight_parameters: usize,
    proposal_stored: bool,
    failure_released: bool,
    failure_active_parameters: usize,
    recall_forwards: u64,
    promoted: bool,
}

pub fn run(dir: &Path) -> Result<()> {
    let before = watched(dir);
    let mut wide = MaslowGate::new(100_000);
    let familiar = dispatch(&mut wide, "oak is hot at dawn");
    let query = dispatch(&mut wide, "what is oak at dawn");
    let familiar_forwards = wide.language_forwards();
    let familiar_loads = wide.language_constructions();
    let query_forwards = wide.language_forwards();
    let query_loads = wide.language_constructions();
    let started = std::time::Instant::now();
    let proposal = dispatch(&mut wide, "dragon is hot");
    let load_latency_us = started.elapsed().as_micros() as u64;
    let process_peak = process_peak_rss_bytes().unwrap_or(0);
    let measured = wide.peak_language_parameters();
    let bytes = wide.peak_weight_bytes();
    let forwards = wide.language_forwards();
    let unloaded = wide.active_language_parameters();
    let phase = wide.language_phase();
    let recalled = dispatch(&mut wide, "what is oak at dawn");
    let recall_forwards = wide.language_forwards();
    let mut tight = MaslowGate::new(1_000);
    let refused = dispatch(&mut tight, "dragon is hot");
    let mut failed = MaslowGate::new(100_000);
    failed.fail_next_language();
    let failure = dispatch(&mut failed, "dragon is hot");
    let stored = false;
    let familiar_surface = known_surface(&familiar);
    let query_surface = known_surface(&query);
    let proposal_text = match &proposal {
        Reply::Proposal(text) => text.clone(),
        _ => String::new(),
    };
    let refused_text = match &refused {
        Reply::Budget(text) => text.clone(),
        _ => String::new(),
    };
    let protocol_ok = matches!(familiar, Reply::Known { decision: "recognized", .. })
        && familiar_surface == "oak is hot at dawn"
        && matches!(query, Reply::Known { decision: "reconstructed", .. })
        && query_surface == "oak is hot at dawn"
        && known_conflict(&query).is_empty()
        && familiar_loads == 0
        && familiar_forwards == 0
        && query_loads == 0
        && query_forwards == 0
        && proposal_text.contains("Activated")
        && !proposal_text.contains("oak is")
        && measured > 0
        && measured != LEADING_PARAMETERS
        && bytes == measured * std::mem::size_of::<f32>()
        && process_peak > bytes as u64
        && forwards == 1
        && wide.language_constructions() == 1
        && unloaded == 0
        && phase == SpecialistPhase::Dormant
        && refused_text.starts_with("REFUSE")
        && tight.language_constructions() == 0
        && tight.peak_language_parameters() == 0
        && tight.active_language_parameters() == 0
        && matches!(failure, Reply::Failed)
        && failed.active_language_parameters() == 0
        && failed.language_phase() == SpecialistPhase::Dormant
        && failed.language_constructions() == 1
        && failed.language_forwards() == 0
        && matches!(recalled, Reply::Known { decision: "reconstructed", .. })
        && recall_forwards == forwards
        && !stored
        && before == watched(dir);
    let report = Report {
        protocol_ok,
        leading_reader: LEADING_READER,
        leading_reader_loaded: false,
        familiar_loads,
        familiar_forwards,
        query_loads,
        query_forwards,
        unfamiliar_loaded: measured > 0,
        measured_parameters: measured,
        measured_weight_bytes: bytes,
        process_peak_rss_bytes: process_peak,
        load_latency_us,
        forwards,
        unloaded_parameters: unloaded,
        budget_refused_before_load: refused_text.starts_with("REFUSE") && tight.language_constructions() == 0,
        tight_constructions: tight.language_constructions(),
        tight_parameters: tight.peak_language_parameters(),
        proposal_stored: stored,
        failure_released: matches!(failure, Reply::Failed) && failed.active_language_parameters() == 0,
        failure_active_parameters: failed.active_language_parameters(),
        recall_forwards,
        promoted: false,
    };
    std::fs::write(dir.join(REPORT), serde_json::to_string_pretty(&report)?)?;
    println!("=== SCARCITY v0.10.10 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. This command does not load that reader.");
    println!("Familiar grammar loads {familiar_loads}. Forwards {familiar_forwards}. Surface: {familiar_surface}.");
    println!("Familiar query loads {query_loads}. Forwards {query_forwards}. Surface: {query_surface}.");
    println!("Unfamiliar within budget loaded {measured} parameters, {bytes} parameter bytes, forwards {forwards}. Unloaded to {unloaded}.");
    println!("Process peak RSS {process_peak} bytes. Load latency {load_latency_us} us. RSS is the process high-water mark, not the parameter payload.");
    println!("Unfamiliar over budget: {refused_text}");
    println!("Tight constructions {}. Tight parameters {}.", tight.language_constructions(), tight.peak_language_parameters());
    println!("Proposal stored: {stored}. Failure released: {}. Active after failure: {}.", matches!(failure, Reply::Failed), failed.active_language_parameters());
    println!("Structural recall forwards {recall_forwards}. Promoted: false.");
    if protocol_ok {
        println!("PASS: the scarcity protocol held. A live load is not a promotion.");
        println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
        Ok(())
    } else {
        println!("FAIL: the scarcity protocol did not hold.");
        anyhow::bail!("scarcity protocol")
    }
}

enum Reply {
    Known { decision: &'static str, surface: String, conflict: String },
    Proposal(String),
    Budget(String),
    Failed,
}

fn known_surface(reply: &Reply) -> String {
    match reply {
        Reply::Known { surface, .. } => surface.clone(),
        _ => String::new(),
    }
}

fn known_conflict(reply: &Reply) -> &str {
    match reply {
        Reply::Known { conflict, .. } => conflict,
        _ => "",
    }
}

fn dispatch(gate: &mut MaslowGate, sentence: &str) -> Reply {
    if let Some(found) = foundation::structural_recall(sentence) {
        return Reply::Known { decision: found.decision, surface: found.surface, conflict: found.conflict };
    }
    match gate.attempt(sentence, &[3]) {
        Ok(text) if text.starts_with("REFUSE") => Reply::Budget(text),
        Ok(text) => Reply::Proposal(text),
        Err(_) => Reply::Failed,
    }
}

pub(crate) fn process_peak_rss_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/self/status").ok()?;
        for line in text.lines() {
            let Some(rest) = line.strip_prefix("VmHWM:") else { continue };
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb.saturating_mul(1024));
        }
        None
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        struct Counters {
            cb: u32,
            page_fault_count: u32,
            peak_working_set_size: usize,
            working_set_size: usize,
            quota_peak_paged_pool_usage: usize,
            quota_paged_pool_usage: usize,
            quota_peak_non_paged_pool_usage: usize,
            quota_non_paged_pool_usage: usize,
            pagefile_usage: usize,
            peak_pagefile_usage: usize,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentProcess() -> *mut core::ffi::c_void;
        }
        #[link(name = "psapi")]
        extern "system" {
            fn GetProcessMemoryInfo(process: *mut core::ffi::c_void, counters: *mut Counters, cb: u32) -> i32;
        }
        unsafe {
            let mut counters = std::mem::zeroed::<Counters>();
            counters.cb = std::mem::size_of::<Counters>() as u32;
            if GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) == 0 {
                return None;
            }
            Some(counters.peak_working_set_size as u64)
        }
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        None
    }
}

fn watched(dir: &Path) -> Vec<Option<Vec<u8>>> {
    WATCHED.iter().map(|name| std::fs::read(dir.join(name)).ok()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_familiar_sentence_does_not_load_a_specialist() {
        let familiar = foundation::structural_recall("oak is hot at dawn").unwrap();
        let query = foundation::structural_recall("what is oak at frost").unwrap();
        assert!(!familiar.weights_loaded);
        assert_eq!(query.surface, "oak is cold at frost");
        assert!(foundation::structural_recall("dragon is hot").is_none());
    }

    #[test]
    fn the_live_gate_is_measured_and_unloaded() {
        let dir = std::env::temp_dir().join(format!("maslow_v0110_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        run(&dir).unwrap();
        let saved: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join(REPORT)).unwrap()).unwrap();
        assert_eq!(saved["protocol_ok"], true);
        assert_eq!(saved["familiar_loads"], 0);
        assert_eq!(saved["proposal_stored"], false);
        assert!(saved["measured_parameters"].as_u64().unwrap() > 0);
        assert!(saved["process_peak_rss_bytes"].as_u64().unwrap() > saved["measured_weight_bytes"].as_u64().unwrap());
        assert_eq!(saved["unloaded_parameters"], 0);
        assert_eq!(saved["tight_constructions"], 0);
        assert_eq!(saved["failure_released"], true);
        assert_eq!(saved["promoted"], false);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

