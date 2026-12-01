# Maslow v0.9.5.2 — Structural reconstruction

**Status:** locked. No training. The language weights stay frozen. v0.9.4.7 stays the leading reader.

A recognized query is filled back into the grammar's own assertion slot, `{w} {e} is {v}`. The words come from the ledger fields. The sentence is computed on the request and is not written into the ledger or into a second store.

| Request | Response |
|---|---|
| Query, ledger status `consistent`, fields in the grammar | `consistent seeded: {when} {entity} is {value}` |
| Query, any other status, or no record | `REFUSE` and the status. The retained color is not printed. |
| Assert, negate, or unrecognized wording | `REFUSE`. No weights are loaded. |

`seeded` is the evidence boundary. The line is a reconstruction of a retained record, not a claim that the color is true. An assert is not confirmed. A contradicted, unverified, invalid, or absent record does not become a sentence.

`maslow reconstruct` reads `maslow_v095_facts.json` and does not create it. A second wording of the same consistent record reconstructs the same sentence. The ledger bytes are unchanged.
