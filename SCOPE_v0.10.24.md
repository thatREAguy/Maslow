# Maslow v0.10.24 — Same thousand facts, local adjudication

**Status:** locked. v0.10.20 remains the knowledge baseline. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. No candidate is promoted. This is not a 99.4% result.

**Starts after:** v0.10.23. The thousand-fact protocol held. Writing the ledger took 305.6 seconds because every insert re-adjudicated every slot and re-parsed its evidence. Asking took microseconds.

Command: `maslow.exe scale`. The fact list is unchanged.

A new ledger fact is indexed by entity, context, and relation. Only that slot is reevaluated. Evidence in the slot is parsed once. The thousand structural sentences are admitted together and adjudicated once per touched slot. One-at-a-time admission of the same sentences must produce the same inventory.

The comparable outcome is not the inventory hash. Withdrawal seals are random, so the hash changes on every run. The comparable outcome is the one v0.10.23 already printed:

- structural stored 1000 of 1000
- neural said 3 expected 3 when the labeled sentences match
- structural checked 1006
- standings consistent 1001, contradicted 2, unverified 2, retracted 1
- a torn file does not revive the contradicted oak

Acquisition time should fall. It is still a measurement, not a score. The grammar cannot yet name 10,000 distinct facts, so that run is not started. Query checks still compare a question with the standing already stored. An independent expected answer for every fact is not part of this rerun.
