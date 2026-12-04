# Maslow v0.10.44 — Adjudication

**Status:** implemented. The same 16 inputs from v0.10.43 are the control. The sandbox test used an untrained checkpoint. The training machine has not pasted this run. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. Nothing is promoted. This is not a 99.4% result.

## What changed

A fact with live file support on both sides of `conducts` / `does-not-conduct`, or `holds-heat` / `sheds-heat`, is `contradicted`. It is not recalled. Withdrawal now uses the live file count. One remaining witness is `unverified`, so recall and the rule agree. An unrecognized inbox sentence becomes `unparsed` only when two evidence files state that same line. It can then be recalled without another reading. It is not a new grammar, and the conductivity rule does not use it. A neural proposal with no file witness stays unverified.

## Control

The files in `examples/outside/` are the v0.10.43 inputs. The kiln path is still emitted and not stored. `cup` is still refused. `pebble` and `tile` are still undetermined. `chalk conducts electricity` and `chalk does not conduct electricity` are now `contradicted` and are not recalled. `basalt consists wholly in schist` and `kiln bonds post and lug` are recalled from the evidence files. Only `slate conducts electricity` is read a second time.

In the sandbox, first reads were 16 and second reads were 1. Neural forwards were 34. After one `schist` witness was withdrawn, that fact was `unverified`, it was not recalled, and the kiln path dropped. Restart forwards were 0. The reader stays loaded between readings, so this is not a peak-RAM measurement. The rule is still supplied. It is not induced.
