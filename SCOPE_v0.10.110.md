# Maslow v0.10.110 — A recall sample is 100 asks

**Status:** implemented. Not yet run on the training machine. Not promoted. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. This is not a 99.4% result. This is not autonomous learning.

The command is `seat`. `pipe` is unchanged. Its median of 2,000 ns stays the measurement that did not hold. The bound was not raised to 2,500 ns. One timer tick was the whole sample. This command times 100 asks and divides by 100, then takes the median of 100 such samples. The line is still under 2,000 ns per ask.

The route score is the same clause and stem path. The closed-head count stays 1 of 20. The v0.10.109 count of 20 of 20 was that path, and it was not a promotion.

A separate file, `maslow_v01110_route.safetensors`, is written only when the printed paraphrase count is above 1 of 20, structural forwards are 0, false assertions are 0, no paraphrase is `consistent`, and this per-ask median is under 2,000 ns. If any line fails, nothing is written. The locked checkpoint is not overwritten. The docs do not call the reader promoted until this command prints that the file was written.

A local mechanism test checks that the locked bytes do not change. That test is not the training-machine result.
