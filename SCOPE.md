# Maslow v0.1 Scope Lock

Locked: 2026-11-29

## Objective
Pure-Rust, Candle-based modular AI. Active footprint controlled by deterministic Maslow gate. Only required specialists load under residual budget. Interchangeable domain brain frameworks (Doctor, Lawyer, Librarian, etc.).

## In Scope
- Budget-aware Maslow gate (hierarchical eligibility, structured refusal, extreme-outcome memory)
- Two Candle specialists: language/memory and planning (tiny/minimal configs)
- BrainFramework trait + Doctor, Lawyer, Librarian brains
- End-to-end: gate selects → specialists load/run → result → optional extreme snap
- Single binary, no Python runtime

## Out of Scope
- Full pretraining / large distillation
- Additional domain brains beyond first three
- Multi-GPU, distributed, WebGPU
- Long-term memory beyond extreme snaps
- Production serving / API

## Sequenced Steps
1. Complete language specialist (Candle)
2. Add planning specialist
3. Gate ↔ specialist integration
4. Brain framework wiring
5. End-to-end test harness
6. Tag v0.1.0-scope-lock

## Success Criteria
- Active params stay under declared budget per task
- Switching brains changes loaded specialist set
- No specialist runs unless gate-selected
- Extreme memory only on large outcomes
- Clean cargo build --release
