# Maslow v0.9.11 — One trained reading

**Status:** locked. The gate, ledger, and structural parsers are unchanged. The reader is the existing role model, 70,235 parameters, pointer weight 0.50.

`coal appears black by sunset` is not a structural sentence. It is in the reader's training family. The command restores that checkpoint, accepts the reading only when the entity, context, and color are words in the sentence, and writes one ledger fact.

`what sunset coal` is then answered from that fact. The reader is not loaded for it.

An entered fact is left in place when verification rebuilds seeded evidence. No second memory store.
