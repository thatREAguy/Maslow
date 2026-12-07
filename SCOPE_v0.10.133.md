# Maslow v0.10.133 — Sealed batch

**Status:** ran on the training machine. Seven of eight sentences were acquired. One was not stored. The installed file was not rewritten. Step 4 stays open. The four frozen rows stay failed. This is not a 99.4% result. This is not autonomous learning.

`batch` loads `maslow_v01119_own.safetensors` and does not write it. The checkpoint is copied into the run directory and compared before and after. Eight sentences are sealed in `src/batch.rs`. None of the entities or contexts is in the spread lesson, the wide set, the holdout, the earlier eights, or `quoll` / `voel`. Every outcome is a color the lesson already uses. The parser does not read the sentences.

| Arm | Sentences | What the ledger is asked to do |
|---|---|---|
| keep | `civet is white at swale`, `okapi is not black at butte`, `bilby is gray at gulch`, `kudu is not dark at cirque` | A neural proposal stays unverified. One parsed file makes it `consistent`. The same bytes again do not count. A second, different file is a second witness. After restart the sentence is recalled with the reader closed. The opposite sentence then makes it `contradicted`, and the next recall is empty. |
| bare | `saiga is yellow at corrie`, `oribi is not blue at atoll` | The proposal is admitted and no document is offered. It stays `unverified`. A query is refused. |
| copy | `coati is green at oasis`, `fossa is not orange at karoo` | One parsed file makes it `consistent`. The same bytes again leave the witness count at 1. It is not contradicted. |

A decoded tuple is admitted only when it matches that sentence. A miss is not stored and is not given the gold fields. Witness lines are read from document bytes. The twenty route paraphrases are not scored. Their 0/20 on this file stays 0/20. One exact row is not a suite, and eight rows in this template are not step 4.

The training machine printed the pass. The file stayed frozen. Parameters stayed 70,235. Acquisition was 7 of 8. All four affirmative sentences were exact. Three of the four negative sentences were exact. `okapi is not black at butte` was read as `okapi|at|is not|black`. The entity, the relation, and the outcome matched. The context pointer selected `at` instead of `butte`. That row was not admitted.

The two unsupported proposals, `saiga` and `oribi`, stayed `unverified` and were not answered, including after restart. Five acquired rows were shown a duplicate, and the witness count did not rise. `coati` and `fossa` stayed at one witness and were still `consistent` after restart, with the reader closed and 0 forwards. `civet`, `bilby`, and `kudu` had a second distinct file, were reconstructed after restart, and were then `contradicted`. The next recall on each was empty. No claim was supplied. Step 4 stayed closed false.
