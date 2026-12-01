# Maslow v0.9.7.2 — A malformed action is refused on reload

**Status:** locked. No training. No new parameters. The color request path stays locked.

The action file now contains two records that look admissible but do not match their keys. One stores the wrong subject. One stores the wrong context. The restarted load reads that file, refuses both before checking a template, and counts those refusals from the walk.

The load does not open the color ledger. It still runs after that file is removed. The parent compares its own walk with the reload walk. It does not copy the counts from a fixed table.

This is not an independently trained neural specialist and not an autonomous action-execution system. v0.9.4.7 stays the leading reader. Multi-fact composition remains the next objective, and it is not started here.
