# Maslow v0.10.87 — A rule arrives when its exposures do

**Status:** ran on the training machine. Not promoted. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. This is not a 99.4% result. This is not autonomous learning.

The command is `when`. `temporal` remains the ladder command. `stream` is unchanged. The frozen extension does not move. The evidence gate stays at two documents.

`stream` derived every cue from the whole clarification directory before the first sentence. This command does not. The journal in `examples/when/journal.txt` is the clock. It has no subject and no pattern name. A clarification file is read only when its line is reached. The vote list starts empty.

No cue is a rule at the first sentence. One exposure is not a rule. Two exposures that name the same end, and no exposure that names the other end, make a rule at that moment. A later sentence with that cue is licensed without opening the reader. The code does not know that `or` means left or that `by` means right. The candidate set is still only the two ends of the supported-noun list.

Before a cue is a rule, a sentence with that one cue and two supported nouns opens the reader and admits nothing. The open is the cost of not yet having the rule. It is not a witness. After the rule exists, the same kind of sentence does not open the reader. `elm or ash` is licensed as `elm` even though the extension selects `ash`. `pit or cow` is licensed as `pit` even though the extension selects `cow`. `ivy by oak` is licensed as `oak`, and the extension agrees. That agreement is reported. It is not a second discovery. A larger document count does not choose the noun.

A second naming of the other noun drops that cue immediately. The nouns the cue had licensed are withdrawn before the next sentence. The other cue stays. The next sentence of the dropped cue opens the reader again and admits nothing. A source naming is not withdrawn, because it was not licensed by the cue.

One sentence the extension cannot name, and that has only one supported noun, still opens the reader after both cues have been learned. Admission of that noun is not required. The score is read after the journal.

Restart loads no checkpoint. Forwards stay 0. The same files derive the cues again. The opposed cue is still absent. Its nouns stay retracted. The other cue's noun stays.

No parameter is added. Nothing is promoted.

A local mechanism test on an untrained checkpoint checks the empty start, the late acquisition, the closed reader on a licensed sentence, the immediate drop, and the withdrawal. On that untrained checkpoint the residual sentence happened to name `oak`. That noun is not a locked-reader result, and the protocol does not require it.

The training machine reported the locked reader. Rules were `none` at the first sentence. One `or` exposure did not license. `or:left:2` appeared only after the second agreeing exposure. `elm` was licensed against the extension, which would have selected `ash`. `pit` was licensed against the extension, which would have selected `cow`. One `by` exposure did not license. `by:right:2` appeared only after the second agreeing exposure. `oak` at `glen` was licensed, and the extension agreed. `peg` had 4 documents and `ann` had 2. `yam` had 4 and `fig` had 2. `ivy` had 4 and `oak` had 2. The larger count was not selected. A second naming of `peg` dropped `or` immediately and withdrew `elm` and `pit`. `ann` stayed, because it was a source naming. `by` stayed, and `oak` stayed. Early neural forwards were 4. Licensed neural forwards were 0. Returned neural forwards were 1. Uncovered neural forwards were 1. Every open abstained, including `oak is damp at wick lo do`. The locked reader did not name `oak`. Evidenced but wrong was 0. The gate stayed at two documents. Reload derived `by:right:2` only. `elm` and `pit` stayed retracted. `oak` stayed. Forwards on reload were 0. No parameter was added. Nothing is promoted.

The v0.10.86 rerun passed the corrected parent check. Its measurements did not change. Neural forwards were still 1, and the locked reader still abstained.
