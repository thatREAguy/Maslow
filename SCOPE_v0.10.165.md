# Maslow v0.10.165 — Phase 4

**Status:** ran on the training machine. The protocol held, including reload. The installed file was not trained. The architecture stayed one block, a 32-byte window, and 70,235 parameters. The locked checkpoint was not overwritten. `service` is not this command. `phase 4 closed true.` This command printed `step 4 closed false` because it does not rewrite phases 1, 2, or 3. Those three are already closed on this same file. The lock in `SCOPE_v0.10.145.md` says step 4 closes only when all four have closed. They have. Step 4 is closed. This is not a 99.4% result. This is not autonomous learning.

The seated file and the locked checkpoint stayed distinct. Both hashes were printed before the read, inside the read, and the seated hash was printed again on reload.

| File | SHA-256 |
|---|---|
| `maslow_v01119_own.safetensors` | `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30` |
| Locked checkpoint | `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942` |

The reader in service was the scored file. A side file was not scored. The frame path was not called. Forwards were 16. All eight matched. `same bytes false.`

The bytes in `weights/` are the reader from before this seat. They are not this hash.

The v0.10.31 ladder command is `ladder-retain`. `retain` is only the phase 3 command.

```text
maslow.exe inservice
```
