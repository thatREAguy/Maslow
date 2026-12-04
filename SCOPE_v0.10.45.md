# Maslow v0.10.45 — Association

**Status:** implemented. The sandbox test used an untrained checkpoint. The training machine has not pasted this run. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. Nothing is promoted. This is not a 99.4% result.

## Opposition

`oppose_bound` now requires two live witnesses on both sides, which is the same threshold the rule uses to block a conclusion. One opposing witness does not mark the other fact contradicted and does not stop the path. The check builds one index per call. It still walks the whole ledger on every write. That remains a scaling limit.

## What was tested

An unfamiliar sentence is associated with an existing pattern only when two different verified bindings show the same substituted span. The mapped fact is used by the existing binder and is not stored. The words of the span are not in the admit path. The alignment procedure is supplied. It is not an induced rule, and it is not a reading from the neural reader.

In the sandbox, `bonds` had two exposures and transferred to `forge`. `consists wholly in` had two exposures and transferred to `pebble`. `retains` had one exposure and did not transfer to `box`. One withdrawn exposure dropped the `bonds` support to 1, and the forge path dropped. The pebble mapping stayed. `copper does not conduct electricity` had one witness. `copper conducts electricity` stayed consistent, and the wire path still fired. First reads were 8. Second reads were 0. Neural forwards were 16. Restart forwards were 0. The reader proposals did not supply the mapped words.
