# Maslow v0.10.84 — Interpretation before admission

**Status:** implemented. The training machine has not pasted this run. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. Nothing is promoted. This is not a 99.4% result. This is not autonomous learning.

`resolve` leaves the evidence gate at two documents. `peg` has four documents and `ann` has two. The larger count does not choose the noun.

| Check | What it does |
|---|---|
| Two supported nouns in one sentence | Hold both. `ann`/`peg` and `kit`/`yew` are this case, and so are `ann`/`ox` and `kit`/`ax`. |
| Both readers name different nouns, and both nouns are subjects | Hold both. Do not keep the one with more documents. |
| One reader names the outcome or the context | That word is not a subject. The other noun can reach the gate. |
| The readers agree, and only one noun is supported | That noun reaches the unchanged gate. |
| A later line names one subject | Only a noun that is in the sentence can be named. It still needs two documents. |

A clarification that names `brass` for the bay sentence is refused, because `brass` is not a subject of that sentence. One document, one contradiction, and one unrelated pair are still refused by the gate. The score file is opened after the ledger is saved. Nothing is promoted.
