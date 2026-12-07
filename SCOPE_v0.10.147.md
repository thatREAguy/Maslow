# Maslow v0.10.147 — Absent context

**Status:** built. Not run. The installed reader is not trained by this file. The copy is not installed. Phase 1 is not closed. The `bare` row stays 3 of 8 from v0.10.146 and is not rewritten. Step 4 stays open. This is not a 99.4% result. This is not autonomous learning.

The context pointer now has one extra class. Its logit is fixed at 0. No parameter is added. The count stays 70,235. A word is kept only when its score is strictly greater. The class does not look for `at`. An empty field is empty. It is not a parser blank.

The slot loss no longer drops a missing place. That row trains the absent class. A place that is written still trains the word span.

`place` trains a copy for 200 steps on four pairs that are not the bare eight. Each pair is the same words with and without a place. The copy is scored on the bare eight and is not seated. Phase 1 still belongs to `eight` on the installed file.

```text
maslow.exe place
```
