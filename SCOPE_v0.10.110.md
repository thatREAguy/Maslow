# Maslow v0.10.110 — A recall sample is 100 asks

**Status:** ran on the training machine. The route file was written. The locked checkpoint was not overwritten. v0.9.4.7 remains on disk at 70,235 parameters. `maslow route` opens `maslow_v01110_route.safetensors` when that file is present. The bytes are not in this repository. This is not a 99.4% result. This is not autonomous learning.

The command is `seat`. `pipe` is unchanged. Its median of 2,000 ns stays the measurement that did not hold. The bound was not raised to 2,500 ns. One timer tick was the whole sample. This command times 100 asks and divides by 100, then takes the median of 100 such samples. The line is still under 2,000 ns per ask.

The route score is the same clause and stem path. The closed-head count stays 1 of 20. The v0.10.109 count of 20 of 20 was that path, and it was not a promotion.

A separate file, `maslow_v01110_route.safetensors`, is written only when the printed paraphrase count is above 1 of 20, structural forwards are 0, false assertions are 0, no paraphrase is `consistent`, and this per-ask median is under 2,000 ns. If any line fails, nothing is written. The locked checkpoint is not overwritten. The docs do not call the reader promoted until this command prints that the file was written.

A local mechanism test checks that the locked bytes do not change. That test is not the training-machine result.

The training machine ran `seat`. The clause and stem path scored 20 of 20. That is above the closed-head count of 1 of 20. Structural forwards were 0. Structural semantic was 60 of 60. False assertions were 0. Consistent paraphrases were 0. Reload held. Routing was 100 of 100. The reader activated 40 times. The file was 122,011 parameters. One recall sample was 100 asks. The median of 100 samples was 1,909 ns per ask. That is under 2,000 ns. The v0.10.109 median of 2,000 ns on single asks stays the measurement that did not hold.

The command wrote `maslow_v01110_route.safetensors` beside the locked file. It did not write the locked file. `maslow route` opens the new file and scores it with this same path. Other commands still open v0.9.4.7. `serve` does not open this reader. The weights are not published.

This 20 of 20 is the clause and stem path. It is not the closed-head score. The closed-head score stays 1 of 20. A programmed frame is not an acquired rule.
