# Maslow v0.10.86 — Choose a cue, do not inherit leftmost

**Status:** ran on the training machine. The corrected parent check passed on the rerun. Not promoted. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. This is not a 99.4% result. This is not autonomous learning.

The command is `stream`. `transfer` remains the ladder command. The frozen extension does not move. The evidence gate stays at two documents.

`habit` could only confirm `leftmost`. This command scores two positions, left and right, against the same corrections. A cue is a token in the sentence that is not itself a supported noun. A cue becomes a rule only when at least two corrections name the same end and none name the other end. The code does not know that `or` means left or that `by` means right. One vote is not a rule. Two cues on one sentence match no single rule. An unknown cue matches no rule. A noun that is neither end is not a third rule. The candidate set stays closed.

The input is one file, `examples/stream/input.txt`. It has no kind column. Clarifications sit in one directory and are matched by the sentence they name. They are not stored as a rule. The score is read after admission.

On this fixture the corrections separate `or` to the left end and `by` to the right end. `near` has one vote and does not transfer. A sentence is licensed only when it has exactly one cue and that cue is a rule, so a second cue cannot be claimed by whichever rule remains. `fig or yam` is licensed as `fig` even though `yam` has more documents and the frozen extension selects `yam`. `ivy by oak` is licensed as `oak`, which the extension also selects. That agreement is reported. It is not treated as an independent discovery. Sentences with both cues, an unknown cue, no cue, or two namings are held. The reader stays closed on those holds. One sentence the extension cannot name, and that has only one supported noun, opens the reader. Admission still requires that noun. An open is not assumed to succeed.

Restart loads no checkpoint. Forwards stay 0. The same files derive the cues again. Withdrawing the `or` clarifications drops that cue and retracts the fact it licensed. The `by` cue and its fact stay. A source naming stays, because it was not licensed by the withdrawn cue.

No parameter is added. Nothing is promoted.

A local mechanism test on an untrained checkpoint checks the split, the refusals, the two licenses, the closed reader on the holds, and the withdrawal. That test is not the locked reader. On that untrained checkpoint the residual sentence happened to name `oak`. That noun is not a locked-reader result.

The training machine reported the locked reader. `fig` was licensed against the extension and against the larger document count. `oak` at `glen` was licensed, and the extension agreed. `near` stayed at one vote. Both-cue, unknown-cue, no-cue, and two-naming sentences abstained. Evidenced but wrong was 0. The gate stayed at two documents. `oak is damp at wick lo do` opened the reader once. The locked reader abstained. It did not name `oak`. Neural forwards were 1. Reload derived `by:right:2 or:left:2` again, then `by:right:2` after the `or` files were removed. Forwards on reload were 0. The child printed `PASS: the stream reload held.` The parent looked for the cues in the other order and returned `stream reload did not hold`. No measurement changed. The rerun, after that check was corrected, passed. Neural forwards were still 1. The locked reader still abstained. No parameter was added. Nothing is promoted.