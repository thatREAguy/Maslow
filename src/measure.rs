//! One reading of process memory.
//! `rss_bytes` is the current working set. Training samples it and keeps the maximum.
//! `peak_rss_bytes` is the operating system's high-water mark for the process.

pub fn rss_bytes() -> u64 {
    current_rss().unwrap_or(0)
}

pub fn peak_rss_bytes() -> Option<u64> {
    peak_rss().filter(|bytes| *bytes > 0)
}

#[cfg(target_os = "linux")]
fn current_rss() -> Option<u64> {
    status_kb("VmRSS:")
}

#[cfg(target_os = "linux")]
fn peak_rss() -> Option<u64> {
    status_kb("VmHWM:")
}

#[cfg(target_os = "linux")]
fn status_kb(prefix: &str) -> Option<u64> {
    let text = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in text.lines() {
        let Some(rest) = line.strip_prefix(prefix) else {
            continue;
        };
        let kb = rest.split_whitespace().next()?.parse::<u64>().ok()?;
        return Some(kb.saturating_mul(1024));
    }
    None
}

#[cfg(target_os = "windows")]
fn current_rss() -> Option<u64> {
    windows_sets().map(|(_, current)| current)
}

#[cfg(target_os = "windows")]
fn peak_rss() -> Option<u64> {
    windows_sets().map(|(peak, _)| peak)
}

#[cfg(target_os = "windows")]
fn windows_sets() -> Option<(u64, u64)> {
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
            None
        } else {
            Some((counters.peak_working_set_size as u64, counters.working_set_size as u64))
        }
    }
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn current_rss() -> Option<u64> {
    None
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn peak_rss() -> Option<u64> {
    None
}
