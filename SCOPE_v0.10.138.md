# Maslow v0.10.138 — Operation masses

**Status:** ran on the training machine. The installed reader was not trained. The read printed PASS. The parent then rejected its own wording and did not reload. Hue's recorded miss was not rewritten. No sentence was selected. Phase 1 is not closed. Phases 2 and 3 were not run. Step 4 stays open. The original twenty are not this score. This is not a 99.4% result. This is not autonomous learning.

`mass` read the frozen 70,235-parameter file. One block. Window 32. It did not train. It did not admit. It did not apply a color clash. It did not call `serve`. It did not call `route`. Steps 0. The file was not rewritten. Each of the 46 readings printed forwards 2.

The parent looked for `trained false. file rewritten false. checkpoint frozen true.` The read prints `trained false. steps 0. file rewritten false. checkpoint frozen true.` The file-byte check and the locked-checkpoint check had already passed. Those failures use different errors. Reload was not spawned. The scores below are the child log. The parent PASS was not printed.

## Hue, reread and not rewritten

`addax is white at coulee` stayed `addax|coulee||white` on both sum and mean. The operation word was `white` on both. Sum masses: addax 0.0001, is 0.1423, white 0.8573, at 0.0001, coulee 0.0001. Mean masses: addax 0.0000, is 0.0712, white 0.1715, at 0.0000, coulee 0.0000. The relation was empty on both. That empty field is not the word `abstain`. Operation hit was false on both. Forwards 2. This does not replace the v0.10.137 record.

## Seen rows, prior labels beside today's scores

Seven affirmative sentences had a recorded relation `is`. The operation word was `is` on 6 of 7 sums and 7 of 7 means. The sum miss was `serval is white at erg`: white 0.5843 over is 0.3811, fields `serval|erg||white`. The mean put `is` back at 0.1906 over white 0.1169, fields `serval|erg|is|white`. `quoll`, `hyrax`, `civet`, `bilby`, `saiga`, and `coati` hit both poolings. Their fields matched the sentence. Exact is not the gate.

Four negative sentences had a recorded relation `is not`. The operation word was `not` on 4 of 4 sums and 4 of 4 means: `nyala`, `kudu`, `oribi`, and `fossa`. Their fields matched the sentence.

`bongo is green at playa` stayed on `green`: 0.8169 sum over is 0.0440, and 0.1634 mean over is 0.0220. Both fields were `bongo|playa||green`. The relation was empty on both. The mean did not rescue it. That matches the prior empty relation.

`okapi is not black at butte` stayed on `not`: 0.9750 sum and 0.3250 mean. That is not an operation miss. Sum fields were `okapi|butte|is not|black`. Mean fields were `okapi|at|is not|black`. The mean context is still `at`, matching the prior partial row.

## Sealed suite

16 pairs, 32 sentences. Each closed color is used twice. Each pair is one `is` and one `is not`. The suite is not a phase 1 sentence. Nothing was selected because a clash succeeded.

The operation pointer, which is the measurement:

- Affirmative operation `is`: 11 of 16 sums, 14 of 16 means.
- Negative operation `not`: 13 of 16 sums, 13 of 16 means.
- Operation on the color word: 1 of 32 sums and 1 of 32 means.
- Relation empty: 7 of 32 sums and 2 of 32 means.

Do not promote 11 of 16 or 13 of 16. A few operation hits still have the wrong context or the wrong outcome. Exact fields are not the gate.

The only color win was `duiker is orange at sabkha`. Orange was 0.8960 sum and 0.1493 mean, over is 0.0808 and 0.0404. Both fields were `duiker|sabkha||orange`. The relation was empty on both. The mean did not rescue it. The same shape as hue and `bongo`.

The other affirmative operation misses were not the color:

- `nilgai is yellow at jebel` stayed on `nilgai` on both (0.7516 sum, 0.1253 mean). Fields `nilgai|jebel||yellow`. Relation empty on both.
- `hirola is yellow at barchan` put the sum on `barchan` (0.7701 over is 0.2285). The mean put it on `is` (0.1143 over barchan 0.1100). Sum fields `hirola|barchan||yellow`. Mean fields `hirola|barchan|is|yellow`.
- `blesbok is dark at scarp` put the sum on `blesbok` (0.5325 over is 0.4674). The mean put it on `is`. Sum fields `blesbok|scarp||dark`. Mean fields `blesbok|scarp|is|is`. The mean outcome is the word `is`, not `dark`.
- `gemsbok is orange at arroyo` put the sum on `gemsbok` (0.5387 over is 0.4608). Orange was 0.0000. The mean put the operation on `is`. Sum fields `gemsbok|arroyo||is`. Mean fields `gemsbok|arroyo|is|is`.

The three negative operation misses:

- `dibatag is not gray at veld` kept operation `is` on both. Is was 0.9137 sum and 0.4568 mean, over not 0.0847 and 0.0282. Fields `dibatag|veld|is|is` on both. The relation is not empty. It is the wrong copula. The affirmative of the same pair also hit `is` and wrote `dibatag|veld|is|is`. Gray was 0.0000.
- `blesbok is not dark at scarp` put the sum on `blesbok` and the mean on `is`, not on `not`. Sum fields `blesbok|scarp||is`. Mean fields `blesbok|scarp|is|is`.
- `gemsbok is not orange at arroyo` put the sum on `gemsbok` and the mean on `is`, not on `not`. Sum fields `gemsbok|at||arroyo`. Mean fields `gemsbok|at|is|is`.

The mean rescued the operation word on `serval`, and on the affirmative `hirola`, `blesbok`, and `gemsbok`. It did not rescue the high color masses, and it did not turn those three negative misses into `not`.

Operation hits whose other fields were still wrong, noted and not the gate:

- `nilgai is not yellow at jebel` was `nilgai|at|is not|jebel`.
- `duiker is not orange at sabkha` was `duiker|at|is not|duiker`.
- `lechwe is not green at yardang` was `lechwe|yardang|is not|lechwe`.
- `hirola is not yellow at barchan` was `hirola|at|is not|yellow`. The outcome is yellow. The context is `at`.

## What this does not do

No rule was added for `is`, `at`, or a color. No parameter was added. The count stays 70,235. No sealed sentence is the next phase 1 sentence. `addax` still has no full relation, so phase 2 cannot use it. An agreeing file for `addax` was not sent. Admitted 0. Clash not applied. The original twenty stay separate. That 0 of 20 is not this measurement and it is not a withholding. The four frozen rows stay failed. Step 4 stays open.

The parent check now looks for the line the read prints, including `steps 0.` A rerun is not required to keep these counts. A rerun would read the same frozen file again.

```text
maslow.exe mass
```
