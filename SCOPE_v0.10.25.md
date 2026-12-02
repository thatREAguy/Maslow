# Maslow v0.10.25 — Ten thousand facts

**Status:** locked. v0.10.20 remains the knowledge baseline. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. No candidate is promoted. This is not a 99.4% result.

**Starts after:** v0.10.24. One thousand facts kept their standing, and batch admission took 80.2 ms. The named grammar could not make ten thousand distinct facts.

Command: `maslow.exe scale`.

The structural grammar now accepts an entity of the form `n` plus four digits, from `n0000` to `n9999`. The five named entities and the 3,705 canonical sentences stay as they were. The neural reader is not given these ids.

Ten thousand expected answers are written before any sentence is parsed. `n0000 is hot at dawn` and `n0000 is cold at dawn` are expected to be contradicted. The other 9,998 are expected to be consistent. A query has to say the expected sentence, not a sentence read back out of the stored standing.

The same ten thousand sentences are admitted one at a time and as a batch. Both timings are printed. Both have to match the expected answers. Lookup uses an index by entity, place, and slot instead of scanning every record.

The five labeled neural sentences are unchanged. They are not unseen wording. A torn file must still keep the later contradiction. The inventory hash includes a fresh seal, so the hash is not the comparison. The standing counts and the expected answers are.
