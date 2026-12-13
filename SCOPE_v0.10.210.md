# Maslow v0.10.210 — Hide

**Status:** locked. Not yet run. This command does not train. It does not change the reader. It does not write a checkpoint. The seated file is not rewritten. The locked checkpoint is not overwritten. The pick files are not rewritten. No copy is installed. This is not a 99.4% result. This is not autonomous learning.

`tahr is gray at cay` does not fall to the mean. `cay` summed to 0.2018. The slot was 0.7974. The role weights are a softmax, so the mass on a word is that sum, and a byte max cannot exceed it. 0.2018 does not beat 0.7974. Comparing the sum, or the max, to the slot does not select `cay`. `bog` and `zee` were already selected under the mean.

Role 1 and role 3 already have a pair penalty at scale 4 in `loss_sign`. That penalty did not keep the context mass off `tenrec`. This command does not add another one.

Hiding the entity string before the context choice is a programmed rule. It is scored on its own line. It is not written into `point_none`. A row the mean already got right, and this rule then misses, is counted as a break. `the night sky appears dark` has the gold context on the same word as the entity.

The three context lines are mean against the slot, sum against the slot, and mean after the entity string is hidden. They are not added. Seed 211 at step 2000. Nothing below is a score until the training machine runs it.

```text
maslow.exe hide
```
