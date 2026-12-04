# Maslow v0.10.32 — Cross-domain synthesis

**Status:** measured on the training machine. The printed checks match the sandbox run. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. No candidate is promoted. This is not a 99.4% result.

`synthesis` asks whether an old fact and a newly acquired fact, from two domains, can form a conclusion that was never supplied, and whether that conclusion disappears when its support is withdrawn. The reader is not opened.

## Protocol

The custody domain is admitted first, with two witnesses:

- `oak holds lamp at dawn`
- `oak holds bell at dawn`

No conclusion is available from custody alone.

The temperature domain is acquired afterward:

- One witness of `lamp is hot at dawn` leaves that fact unverified. The conclusion stays absent.
- The second witness makes it consistent. The conclusion is `oak holds a hot lamp at dawn`.

That sentence is not written into the ledger and is not evidence for any record. The wording is a harness template, `{holder} holds a {attribute} {thing} at {context}`, applied only where a consistent `holds` fact and a consistent `hot` or `cold` fact share the thing and the context. It is not a discovered rule.

Controls that must not enter the conclusion:

- `bell is open at dawn` is another attribute family. Openness does not cross.
- `lamp is hot at frost` is the same attribute in another context. Frost does not answer for dawn.
- `oak is hot at dawn` is not stored. Holding a hot lamp does not make the holder hot.

## Withdrawal

A parsed fact stays consistent while one file witness remains. Withdrawing only the second temperature witness leaves `lamp is hot at dawn` consistent, so the conclusion stays. Withdrawing both temperature witnesses retracts that fact. The conclusion disappears. `oak holds lamp at dawn` stays consistent.

The same is true in the other direction. Withdrawing both custody witnesses retracts `oak holds lamp at dawn`. The conclusion disappears. `lamp is hot at dawn` stays consistent.

Relation records previously ignored full retraction, because only `is` and `is not` were restamped as retracted. A record whose every source is retracted is now retracted for every relation. That is a standing rule. It is not a new inference.

Reload uses the ledger only. The before file still derives the sentence. The after file does not. The record count stays 5 either way. The checkpoint is not loaded. Neural opens stay 0.

## Boundary

This is one supplied template over two stored facts. v0.10.26 already named the held entity for a hot query and did not store a third fact. It did not withdraw the support. This command does not use that query. It does not show that the reader reasoned, and it does not show general cross-domain inference. Nothing is promoted.

## Training machine

Release build finished in 47.70 seconds. `synthesis` then printed:

| Check | Result |
|---|---|
| Before the new domain | Custody consistent. Derived false |
| One temperature witness | Derived false |
| Two witnesses | `oak holds a hot lamp at dawn`. Stored false |
| Controls | Openness crossed false. Other context crossed false. Holder became hot false |
| One witness withdrawn | Derived still true. Temperature standing consistent |
| Temperature support withdrawn | Derived false. Custody kept. Temperature retracted |
| Custody support withdrawn | Derived false. Temperature kept. Custody retracted |
| Ledger | 5 records |
| Reader | Opens 0. Forwards 0. Parameters 70,235 |
| Reload | Before withdrawal derived true. After withdrawal derived false. Stored false. Checkpoint loaded false |

This run did not include the test suite. Nothing is promoted.

## Limits

The rule is programmed. `{holder} holds a {attribute} {thing} at {context}` is applied only to a consistent `holds` fact and a consistent `hot` or `cold` fact. Maslow did not discover that rule.

The join scans five records. That does not measure cross-domain reconstruction at a larger catalog.

The facts live in `foundation::Session`. They are not in the adaptive acquisition ledger that stores readings, corrections, and grammatical frames. Those two runtimes are not yet one path.

## Evidence policy

The declared rule is the reading rule. A claim supports a conclusion only while two distinct witnesses remain. The reader source does not count. One witness is unverified and supports nothing. No remaining witness is retracted.

`Ground::confirm_reading`, `revoke_reading`, and `admit` follow that rule. Revoking one of two witnesses returns the reading to unverified.

`foundation::Session` does not follow it for a sentence the parser accepts. `judge_claims` skips the live-file recount when the evidence parses, so one remaining file witness leaves the fact consistent. The conclusion drops only after every witness of that fact is retracted. The training-machine line `one temperature witness withdrawn. derived still true. temperature standing consistent` is that path. An unparsed file fact does recount: two live files are consistent, and one is unverified.

These are not one implementation. The declared rule is two live witnesses. The foundation parsed path is the exception. Unifying that recount is required before synthesis is generalized. It is not part of the recorded pass.

## Progression

| Stage | Objective | Status |
|---|---|---|
| 1 | Combine an old fact and a newly acquired fact across two domains | Demonstrated. The sentence was not stored. The rule was supplied. |
| 2 | Remove the conclusion when its support is withdrawn | Demonstrated only for full retraction of a parsed foundation fact. One remaining witness did not remove it. |
| 3 | Generalize across unfamiliar entities and relationship types | Measured as v0.10.33 `across`. Structural ids and the three existing relations. Not a new relation type. |
| 4 | Combine three or more domains | Measured as v0.10.34 `domains`. The path and the circuit were not stored. One witness of any domain removed both. |
| 5 | Induce a new inference rule from validated experience | Pending. v0.10.36 measured two supplied rules in one binder. It refuses a rule marked induced. It does not acquire a rule. |
| 6 | Scale the join past 10,000 facts | Pending. |

The neural reader stays the 70,235-parameter v0.9.4.7 file. No parameter is added for a later stage. Nothing is promoted.
