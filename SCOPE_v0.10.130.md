# Maslow v0.10.130 — Loss apart from decoder

**Status:** ran on the training machine. Not installed. Step 4 stays open. The parameter count stays 70,235. No parameter was added. The lexical set was not changed. Admitted 0. This is not a 99.4% result. This is not autonomous learning.

The same file was read by both decoders. Seed 0 was the unshuffled lesson. Exposure was 800 and 800. The original eight were not the gate.

| Arm | Loss | Decoder | Wide, three seeds | Sealed, three seeds | Held, three seeds |
|---|---|---|---|---|---|
| A | slot | byte | 43/43, 46/44, 49/50 | 22/24, 20/19, 20/21 | 6/6, 5/5, 5/5 |
| B | slot | word | 52/54, 55/55, 57/59 | 18/19, 17/17, 19/21 | 7/7, 8/8, 7/7 |
| C | word | byte | 53/52, 58/59, 57/58 | 15/15, 16/21, 15/16 | 6/6, 7/7, 7/7 |
| D | word | word | 53/53, 55/55, 55/56 | 17/17, 19/20, 17/18 | 4/4, 5/5, 6/6 |

Pairs are mean then sum. Arm D seed 0 repeated v0.10.129: held 4 of 8, wide 53 of 64 and 53 of 64, sealed 17 of 32 and 17 of 32.

On the slot file, the word decoder raised the wide score and the wide negative count stayed 23, 27, and 26. On the word file, the byte decoder read the original eight as 6 of 8 where the word decoder read 4 of 8. `wren` stayed on `is` in that byte reading. `puck` still put `not` in the outcome slot. The sealed set stayed under 24 of 32. One slot-word seed read the original eight as 8 of 8 and was not installed. Contradiction was not reached.
