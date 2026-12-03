# Maslow v0.10.35 — Bound synthesis

**Status:** measured on the training machine. The printed checks match the sandbox run. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. No candidate is promoted. This is not a 99.4% result.

`recombine` generalizes the three-domain join. It does not add a fourth domain. The reader is not opened.

## What is bound

The rule is still supplied. A conductive path is formed only when the same object has two live witnesses for `made-of`, two for `connects`, and the material named by that evidence has two live witnesses for `conducts electricity`, and fewer than two for `does not conduct electricity`. The circuit sentence is computed from that path. Neither sentence is stored.

The material token is not a branch in the rule. Copper, aluminum, and silver are evidence. Rubber is evidence of `does not conduct`. Mica has one witness of `conducts` and stays undetermined.

Retained properties do not form a path by themselves. Object A recombines with the copper property after that property is already stored. Silver is acquired later and then recombines. Withdrawing one copper witness removes only object A's path and circuit, and leaves A undetermined. Withdrawing B's connection removes only B. Withdrawing C's composition removes only C.

## Evidence

The claims are stored in `foundation::Session`. The source is the document hash. The same bytes are not a second witness, including a copy that differs only by spacing. Withdrawal requires the capability returned when the document was admitted. A copied document does not withdraw it.

The grammar parser still does not accept these sentences. They enter through `note_bound`. One remaining witness leaves the foundation standing `consistent`. The conclusion does not use that standing. It uses the live witness count. This is not yet the universal recount.

## Boundary

The patterns `made-of`, `conducts`, `does-not-conduct`, and `connects` are programmed. So is the path sentence and the circuit sentence. No new relationship type was discovered. The rule was not induced. Nothing is promoted.

## Training machine

Release build finished in 54.66 seconds. `recombine` then printed:

| Check | Result |
|---|---|
| Parser | `conducts` was not acquired |
| Repeated document | A duplicate was false. A spaced copy was false. A copied withdrawal was false |
| Properties alone | Derived false |
| Paths | Copper true. Aluminum true. Silver true. Rubber false. Mica undetermined |
| Circuits | 3. Stored false. Path witnesses 0 |
| Copper witness withdrawn | Foundation standing stayed `consistent`. Live witnesses 1. Copper path and circuit false. Copper undetermined. Aluminum and silver kept |
| Aluminum link withdrawn | Aluminum path false. Copper and silver kept |
| Silver composition withdrawn | Silver path false. Copper and aluminum kept |
| Ledger | 15 records |
| Reader | Opens 0. Forwards 0. Parameters 70,235 |
| Reload | Before withdrawal 3 paths and 3 circuits. After one copper witness 2 paths and 2 circuits. Stored false. Checkpoint loaded false |

This run did not include the test suite. Nothing is promoted.
