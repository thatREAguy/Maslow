# Maslow v0.7 — Specialist dormancy

**Starts after:** v0.6 resume cycles

## Principles
- The core stays minimal.
- Hierarchical eligibility is decided before a specialist is allocated.
- Experience decides whether more learning is justified.
- Only the specialist required for the request becomes active.
- Learned weights survive unloading because they live in the checkpoint.
- Savings are measured as active parameters and weight bytes, against the same forward pass while dormant.
- Storage size is reported separately. Unloading does not shrink the file.
- 99.4% remains a research target, not a result.

## Command
`maslow.exe lifecycle`

## What it checks
1. A learning decision does not construct the specialist.
2. An inference load reports the live parameter count.
3. Release drops that count to zero and refuses another forward.
4. The checkpoint file size is unchanged.
5. Reloading reproduces the same logits.
