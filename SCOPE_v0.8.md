# Maslow v0.8 — Structural memory

**Starts after:** v0.7 dormancy and checkpoint reload on an ordinary request

The 99.4% figure remains a research target. This version measures three different reductions. It does not claim any of them are finished.

## First experiment

Domain: two-integer addition and multiplication, operands in `0..=12`.

Equivalent requests must become one typed structure:

- `2 + 3`
- `2 plus 3`
- `add 2 and 3`

all normalize to `BinOp { op: Add, left: 2, right: 3 }`.

`2 + 4` is a different structure. A stored answer for `2 + 3` must not satisfy it.

## Seeded versus acquired

| Piece | Origin | Counts as learned |
|---|---|---|
| Phrase normalizer | Seeded | No |
| Arithmetic executor | Seeded | No |
| Concrete result stored after a validated execution | Acquired | Yes |
| General rule installed only after two distinct validated examples of the same operation | Acquired | Yes |

The executor is not on the memory path. Before the general rule is acquired, an unseen pair is a miss and must run the executor. After the rule is acquired, an unseen pair is reconstructed and must not run the executor.

## Success criteria

| Requirement | Criterion |
|---|---|
| Structural memory | Persist `BinOp` plus result, or an acquired rule. Do not store the original sentence as the knowledge. |
| Problem normalization | The three addition phrasings above resolve to one structure. |
| Reconstruction | After two validated examples, a third unseen pair of the same operation resolves without the executor. |
| Memory-first execution | A stored structure answers with zero specialist calls and zero active neural parameters. |
| Novelty detection | A pair that is not stored and not covered by an acquired rule authorizes the executor. |
| Validation | A missing operand, an operand outside `0..=12`, or a corrupt stored rule is refused. It is not repaired by guessing. |
| Extreme-outcome memory | A failed structure is stored once. Repeating it does not append a second copy. |
| Persistence | A second process loads the structure file and answers a known pair without running the executor. |
| Resource accounting | Lookup, reconstruction, and specialist execution have separate counters. |

## Benchmark command

`maslow.exe structures`

Run a few thousand requests made of repeated phrasings, exact repeats, and novel pairs. Report:

- Specialist activations before and after the rule is acquired
- False matches (must be 0)
- Reconstruction accuracy on held-out pairs
- Lookup, reconstruction, and specialist counts
- Peak active neural parameters (must stay 0; language is not loaded)
- Bytes of the structure file against bytes of storing every request sentence

## Out of scope

- No new neural specialist
- No change to the language checkpoint
- No claim that structural storage has reached a 99.4% reduction
