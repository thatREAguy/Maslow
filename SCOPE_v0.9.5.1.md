# Maslow v0.9.5.1 — One ledger

**Status:** locked. No training. The language weights stay frozen.

`maslow_v095_facts.json` is the only authority for a stored answer. `maslow_v0947_structures.json` is read once, when the ledger does not exist yet. A later `verify` does not rebuild it.

| Rule | What it replaces |
|---|---|
| A query answer is the ledger value, and only when the status is `consistent`. | Direct reads of the old fact table in `request` and `recall`. |
| `invalid` survives the next `verify`. Evidence is refreshed. The status is not. | Rebuilding the ledger from the structures file. |
| `verify load` asks each key and records the color or `REFUSE`. | A count of consistent records. |
| A ledger write goes to a temporary file, is flushed, then renamed. A file that does not parse is refused and left in place. | A direct overwrite. |

`recall` no longer takes a structures file. `request` does not copy the old table into its readings. v0.9.4.7 stays the leading reader.
