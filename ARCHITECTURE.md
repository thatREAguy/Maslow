<!-- This document describes an earlier project phase. The locked research record is in the SCOPE_v*.md files. The measured tip is v0.10.27; v0.10.28 is locked and not implemented. -->

# Maslow Architecture

## Core
- Pure-Rust Maslow gate with budget awareness and hierarchical eligibility
- Selective activation of specialists under residual budget
- Extreme-outcome semantic memory only

## Specialists (Candle)
Tiny transformers loaded on demand. The implemented networks use FP32. Quantization is a possible future optimization, not a current property of the model.
Initial focus: language/memory and planning.

## Interchangeable Brain Frameworks
To keep the system lightweight and nimble:
- Core brain-region specialists (scheduler, safety, language, planning, etc.) remain always available under the gate.
- Interchangeable domain "brain frameworks" (Doctor, Lawyer, Sales, Librarian, etc.) can be switched in as higher-level specialists.
- These are loaded only when the task requires the domain and residual budget allows.
- Switching is controlled by the same budget-aware gate; only one primary domain framework active at a time unless residual permits more.
- Design supports pluggable traits or a registry so new domain brains can be added without core changes.

This preserves extreme size reduction while enabling domain specialization as we expand.
