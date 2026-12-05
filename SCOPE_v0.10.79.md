# Maslow v0.10.79 — The reader stays closed

**Status:** implemented. The training machine has not pasted this run. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. Nothing is promoted. This is not a 99.4% result. This is not autonomous learning.

`hybrid` is a sequence, not a new reader and not a new grammar. The prenominal rule from v0.10.78 answers first. Where that rule returns a head noun, the reader is not opened. Where a trailing word splits the run and the rule abstains, the locked reader is opened. Its proposal is counted and is not stored.

The order is fixed. A sentence the rule can answer must not be read after the reader has been opened. On this file that is the twelve clear sentences and the twelve head-noun sentences, then the six distractors. The reader is still one block of 70,235 parameters. This command does not split that block, does not add a parameter, and does not train.

A structural answer is not written into the ledger. A neural proposal is not written into the ledger. The rejected proposal is checked and is not stored. Closing the reader is not a learned role. The v0.10.78 result stands: the rule scores the head noun at 12/12, and training the reader to redo that job reached 6/12 while cutting the clear set.
