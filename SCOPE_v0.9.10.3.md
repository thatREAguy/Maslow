# Maslow v0.9.10.3 — One memory reading

**Status:** locked. No new parameters and no new training.

Current working-set samples and the process high-water mark both come from `src/measure.rs`. Windows declares `GetCurrentProcess` once.

`take_balanced` and `with_apart` are test-only. The unused contract-loss helpers and the unread span field are removed. The live pointer loss is unchanged.

The next experiment is the language reader, not another serving change.
