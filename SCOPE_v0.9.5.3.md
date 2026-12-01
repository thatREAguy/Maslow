# Maslow v0.9.5.3 — One request path

**Status:** locked. No training. The transformer is unchanged. v0.9.4.7 stays the leading reader. v0.9.6 is not this scope.

`request`, `reconstruct`, and `recall` call one function, `admit`.

| Step | What it uses |
|---|---|
| Interpret | The seeded grammar. Unrecognized wording stops here. |
| Key | Entity and context from that reading. |
| Admit | A query whose ledger record is `consistent` and whose fields round-trip through `{w} {e} is {v}`. |
| Retrieve | The retained value on that record. No second store. |
| Reconstruct | The slot is filled for the reply only. |
| Reader | Stays dormant. No checkpoint is opened. |

An assert, a negation, a contradicted record, an unverified record, an invalid record, or a missing record is refused. The refusal does not state a color.

`maslow_v0953_request.json` stores the request, the key, the status, and the admission bit. It does not store the reconstructed sentence. `reconstruct` prints the same admission and writes no sentence file. The ledger bytes are unchanged.

Seeded evidence is still not a claim that the color is true.
