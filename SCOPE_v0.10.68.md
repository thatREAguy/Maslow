# Maslow v0.10.68 — Every candidate

**Status:** implemented. The training machine has not pasted this run. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. Nothing is promoted. This is not a 99.4% result. This is not autonomous learning.

The v0.10.67 five-seed reference is run first and has to stay where the training machine left it: discovery 18/45, precision 0.40, recall 1.00, and 15 false refusals of 30 at each floor.

`exact` then judges every rule the frozen search emits. The expected rule is not an argument. A candidate is kept only when two held-out entities carry the whole pattern and no held-out entity opposes it without some other supported context. The ground files are opened after that decision. They are not given to admission.

A shared distractor atom has no second held-out supporter, so that candidate is not kept. A pattern with two supporters is still rejected when an opposing entity has no context outside the rule. An opposing entity that does have another supported context does not reject the rule. The stored exception is returned as itself. The clean question is returned as the derived sentence. A question whose rule was rejected is withheld.

The outside context is a programmed distinction. It is not a cause Maslow discovered. The search is still the frozen search. Source marks do not govern admission. The reader is not opened.
