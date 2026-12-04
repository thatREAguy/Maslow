# Maslow v0.10.43 — Outside the executable

**Status:** implemented. The sandbox test used an untrained checkpoint, not the trained reader. The training machine has not pasted this run. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. Nothing is promoted. This is not a 99.4% result.

`outside` reads unfamiliar sentences, correction documents, a supplied rule, and the expected lines from `examples/outside/`. Those lines are not in the admit path. The checkpoint file is not rewritten.

## What the files do

Sixteen sentences are read once. A proposal is kept and is not a witness. Correction documents then use the existing pattern list. A new entity and an existing relation, such as `basalt is made of schist`, are retained and recalled without a second reading. `kiln bonds post and lug` and `basalt consists wholly in schist` are not claimed. `slate conducts electricity` has one witness, so it is not recalled. `chalk` is both said to conduct and not to conduct, so `pebble` stays undetermined. `resin does not conduct electricity` refuses `cup`. The supplied conductivity rule emits `kiln provides a conductive path between post and lug` and does not store it.

Withdrawing one `schist conducts electricity` witness leaves the live count at 1. The foundation standing stays consistent. The kiln path drops. `basalt is made of schist` stays. Restart reloads that state and does not open the reader.

## Sandbox boundary

The sandbox file was an untrained checkpoint. Its proposal words are not this measurement. First reads were 16. Second reads were 3. Neural forwards were 38. Parameters stayed 70,235. The correction and the rule were supplied. They were not induced.
