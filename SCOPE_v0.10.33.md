# Maslow v0.10.33 — Stage 3, unfamiliar entities and known relations

**Status:** measured on the training machine. The printed checks match the sandbox run. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. No candidate is promoted. This is not a 99.4% result.

`across` is stage 3. It does not replace the measured `synthesis` command. The reader is not opened.

## Protocol

The entities are structural ids. None of `oak`, `kettle`, `river`, `bell`, or `lamp` is used.

The relations are the three the parser already accepts: `holds`, `blocks`, and `follows`. No relation was added to the parser. `n0007 touches n0008 at market` was offered and was not stored.

Old relations are admitted first, with two witnesses. No conclusion is available from them. One witness of `n0008 is hot at market` does not form a conclusion. The second witness forms `n0007 blocks a hot n0008 at market`. Two further temperature facts form `n0010 follows a cold n0011 at storm` and `n0012 holds a hot n0013 at dawn`.

The wording is still the harness schema `{entity} {relation} a {hot|cold} {thing} at {context}`. The relation token is copied from the stored fact. The schema was not discovered.

Controls that do not enter a conclusion:

- `n0014 is open at market`, even though `n0007 blocks n0014 at market`. Openness does not cross.
- `n0008 is hot at frost`. A different context does not answer for market.
- `n0099 is hot at market`. A hot entity with no link does not form a conclusion.

None of the three sentences is stored.

## Witnesses

This command counts live file witnesses. It does not trust `standing` alone. Two live witnesses are required. Withdrawing one witness of `n0008 is hot at market` leaves that fact `consistent` and drops only the blocks conclusion. The follows and holds conclusions stay. Withdrawing one witness of `n0007 blocks n0008 at market` does the same from the relation side. The foundation recount is unchanged, so `synthesis` still keeps a conclusion until every witness of a parsed fact is retracted.

Reload uses the ledger only. The before file derives 3 sentences. The after file derives 2. The checkpoint is not loaded. Neural opens stay 0. The record count stays 10.

## Boundary

This is the same programmed temperature join, with the relation slot filled from `holds`, `blocks`, or `follows`, and with entities outside the five-name cast. It is not a new relationship type. It is not three knowledge domains. It is not an induced rule. It is not a scale result. Nothing is promoted.

## Training machine

Release build finished in 51.76 seconds. `across` then printed:

| Check | Result |
|---|---|
| Unknown relation | `touches` stored false. No parser relation added |
| Named cast | oak, kettle, river, bell, and lamp were not used |
| One relation witness | Derived false |
| Relations alone | Derived false |
| One temperature witness | Derived false. Live witnesses 1 |
| Three joins | `n0007 blocks a hot n0008 at market`. `n0010 follows a cold n0011 at storm`. `n0012 holds a hot n0013 at dawn`. Stored false |
| Controls | Openness crossed false. Other context crossed false. Unlinked entity crossed false |
| One hot witness withdrawn | Standing stayed consistent. Live witnesses 1. Blocks conclusion dropped. Follows and holds stayed |
| One blocks witness withdrawn | Standing stayed consistent. Live witnesses 1. Blocks conclusion dropped. Follows and holds stayed |
| Ledger | 10 records |
| Reader | Opens 0. Forwards 0. Parameters 70,235 |
| Reload | Before withdrawal derived 3. After one witness derived 2. Stored false. Checkpoint loaded false |

This run did not include the test suite. Nothing is promoted.
