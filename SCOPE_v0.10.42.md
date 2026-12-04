# Maslow v0.10.42 — Correction

**Status:** measured on the training machine. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. Nothing is promoted. This is not a 99.4% result.

`close` reads `quartz is blue` once. That proposal is kept and is not evidence. Two different documents then supply `quartz is blue`. Those documents are not induced, and a repeat of the first document is not a second witness. The input and `what is quartz` are recalled with the reader closed. A separate sentence, `quartz is blue beside the hot lamp at dawn`, is derived only while both `quartz is blue` and `lamp is hot at dawn` have two live witnesses. That sentence is not stored. Removing one correction witness drops it. Restart reloads the retained state and does not open the reader.

## Sandbox boundary

The sandbox file was an untrained local checkpoint. It preserved `unmapped-5|sunset|is not|none` as unverified, with no witnesses. The correction was still supplied. Neural opens were 1. Neural forwards were 2. After one withdrawal the live count was 1 and the foundation standing was unverified. Parameters stayed 70,235.

## Training machine

Release build finished in 46.60 seconds. The trained reader mapped `quartz is blue` to `snow|night|is|blue`. That proposal stayed unverified, with 0 witnesses, and it was kept. The correction was supplied, not induced. `quartz is blue` and `what is quartz` were recalled without a second neural open. The derived sentence was not stored. One correction witness left the live count at 1 and the foundation standing unverified. The synthesis dropped. The lamp fact and the proposal remained. Neural opens were 1. Neural forwards were 2. Reload forwards were 0. Parameters stayed 70,235.

The proposal is not the words of the input. `quartz` was not retained in it, and `night` is not in the sentence. This run did not include the test suite. Nothing is promoted.
