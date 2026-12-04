# Maslow v0.10.45 — Association

**Status:** measured on the training machine. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. Nothing is promoted. This is not a 99.4% result.

## Opposition

`oppose_bound` now requires two live witnesses on both sides, which is the same threshold the rule uses to block a conclusion. One opposing witness does not mark the other fact contradicted and does not stop the path. The check builds one index per call. It still walks the whole ledger on every write. That remains a scaling limit.

## What was tested

An unfamiliar sentence is associated with an existing pattern only when two different verified bindings show the same substituted span. The mapped fact is used by the existing binder and is not stored. The words of the span are not in the admit path. The alignment procedure is supplied. It is not an induced rule, and it is not a reading from the neural reader.

In the sandbox, `bonds` had two exposures and transferred to `forge`. `consists wholly in` had two exposures and transferred to `pebble`. `retains` had one exposure and did not transfer to `box`. One withdrawn exposure dropped the `bonds` support to 1, and the forge path dropped. The pebble mapping stayed. `copper does not conduct electricity` had one witness. `copper conducts electricity` stayed consistent, and the wire path still fired. First reads were 8. Second reads were 0. Neural forwards were 16. Restart forwards were 0. The reader proposals did not supply the mapped words.

## Training machine

Release build finished in 43.70 seconds. The structural lines matched the sandbox. `bonds|connects` support was 2. `consists wholly in|made-of` support was 2. `retains|holds-heat` support was 1. The forge path and the wire path were emitted and not stored. After one anvil exposure was withdrawn, `bonds` support was 1, the forge path was gone, and the pebble mapping stayed. The wire path stayed. First reads were 8. Second reads were 0. Neural forwards were 16. Restart forwards were 0. Parameters stayed 70,235.

Seven proposals were kept. None used the file vocabulary: `snow|night|is not|none`, `sky|clouds|is not|white`, `sky|unmapped-4|is not|none`, `sky|unmapped-4|is not|white`, `snow|night|is not|orange`, `sun|day|is not|none`, `sun|clouds|is not|blue`. One of the eight readings repeated a proposal. They stayed unverified and were not witnesses.

The alignment procedure is supplied. It is not induced. This run did not include the test suite. Nothing is promoted.
