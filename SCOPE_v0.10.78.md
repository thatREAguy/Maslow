# Maslow v0.10.78 — The head noun

**Status:** implemented. The training machine has not pasted this run. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. Nothing is promoted. This is not a 99.4% result. This is not autonomous learning.

`head` defines the entity as the head noun. `old pebble is warm at marsh` and `pebble is warm at marsh` are the same proposition. `old` is not the entity. Four candidates each train for 48 updates on 36 sentences. No parameter is added. The leading checkpoint is not written.

| Candidate | Lesson | Loss |
|---|---|---|
| Reference | The 36 varied sentences, no modifier | Masked spans |
| Modifier | The same propositions with and without one modifier | Masked spans |
| Avoid | That modifier lesson | Masked spans, plus the mass sitting on the modifier |
| Balanced | Modifiers, rearrangements, and a trailing `now`, 36 sentences | Masked spans |

The modifier words in the lesson are `big`, `long`, `raw`, `hard`, `wide`, and `flat`. They do not appear in the score file.

Two parsers are scored before any candidate. The first-word parser takes the first remaining content word. It scores the twelve clear sentences and misses every prenominal head. The head rule takes the last word of the one remaining content run, so `old pebble` yields `pebble`. It scores 12/12 on those heads. A trailing `then` splits the run, and the head rule abstains. It scores 0/6 there. A candidate that only ties the head rule has not shown a learned role. A candidate that only beats the first-word parser has beaten the parser that v0.10.77 already showed was too weak.

The twelve clear sentences, the twelve head-noun sentences, and the six distractors are held out of every lesson. A rejected proposal cannot be a training target and is not written into the ledger.
