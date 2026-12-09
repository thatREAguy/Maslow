# Weights

These four files are in `weights/` at commit `1c1d4b1`. They are Apache-2.0, the same license as the source. They are the reader from before the v0.10.163 seat.

| File | Parameters | Role |
|---|---|---|
| `maslow_v01119_own.safetensors` | 70,235 | The installed reader before `peak` was seated. |
| `maslow_v0947_00910001_val.safetensors` | 70,235 | The locked checkpoint. It was not overwritten. |
| `maslow_v01110_route.safetensors` | 122,011 | The route file. |
| `maslow_language.safetensors` | 84,800 | The language transformer. Not the seated reader. |

On the training machine, `inservice` closed phase 4 after the peak copy had replaced the installed file. That seated file's SHA-256 is `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. The locked checkpoint's SHA-256 is `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Those seated bytes are not in this directory. The file here is the reader from before that seat.

`maslow_v0947_reader.safetensors` and `maslow_v0947_00000001_val.safetensors` were not on the old machine.

Commands look for `maslow_v01119_own.safetensors` beside `maslow.exe`, not inside `weights\`. Do not copy the file in this directory over the seated file. That would replace the checkpoint whose hash is recorded above.