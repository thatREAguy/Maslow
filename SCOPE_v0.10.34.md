# Maslow v0.10.34 — Three-domain synthesis

**Status:** measured on the training machine. The printed checks match the sandbox run. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. No candidate is promoted. This is not a 99.4% result.

`domains` is stage 4. It does not replace `synthesis` or `across`. The reader is not opened.

## Protocol

Three claims are acquired separately, each with two witnesses:

- Composition: `object-a is made of copper`
- Electrical property: `copper conducts electricity`
- Connectivity: `object-a connects terminal-x and terminal-y`

Two of the three do not form a conclusion. One witness of connectivity does not form it. All three, each with two live witnesses, form:

`object-a provides a conductive path between terminal-x and terminal-y`

That sentence is not stored. It has no witnesses. Offering it back as evidence is refused.

A second supplied rule reads only that derived path and forms:

`the circuit between terminal-x and terminal-y is closed`

The circuit is not stored. It has no witnesses of its own. If the path is absent, the circuit is absent.

`object-b is made of rubber` and `object-b connects terminal-p and terminal-q` do not form a path. Rubber has no electrical-property claim.

The foundation parser does not accept these sentences. No relation was added to it. `holds`, `blocks`, and `follows` are not these three domains.

## Withdrawal

This ledger follows the declared rule. One remaining witness is unverified and supports nothing. Withdrawing one witness of composition, of the property, or of connectivity removes the path and the circuit. The other two claims stay consistent, with two live witnesses. Reload recomputes both sentences from the before file and neither from the after file. The checkpoint is not loaded. Neural opens stay 0. The claim count stays 5.

The foundation parsed path is unchanged. One remaining file witness there can still leave `standing` consistent. This command does not make that recount universal.

## Boundary

Both rules are programmed. The path rule needs the three sentences above. The circuit rule needs the path. Neither rule was induced. A new relationship type was not acquired. Nothing is promoted.

## Training machine

Release build finished in 38.03 seconds. `domains` then printed:

| Check | Result |
|---|---|
| Parser | The three domain sentences were not acquired. The derived sentence was not admitted |
| Two domains | Derived false |
| One connectivity witness | Derived false. Live witnesses 1 |
| Path | `object-a provides a conductive path between terminal-x and terminal-y`. Stored false. Witnesses 0 |
| Circuit | `the circuit between terminal-x and terminal-y is closed`. Used the derived path. Stored false |
| Rubber | Path false |
| Composition withdrawn | Standing unverified. Live witnesses 1. Path false. Circuit false. Property and connectivity kept |
| Property withdrawn | Standing unverified. Live witnesses 1. Path false. Circuit false. Composition and connectivity kept |
| Connectivity withdrawn | Standing unverified. Live witnesses 1. Path false. Circuit false. Composition and property kept |
| Ledger | 5 claims |
| Reader | Opens 0. Forwards 0. Parameters 70,235 |
| Reload | Before withdrawal path true and circuit true. After one composition witness both false. Stored false. Checkpoint loaded false |

This run did not include the test suite. Nothing is promoted.
