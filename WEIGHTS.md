# Weights

These files are Apache-2.0, the same license as the source.

| File | SHA-256 | Role |
|---|---|---|
| `weights/maslow_v01119_own.safetensors` | `5df7e6bcf86098bc189eaaf6be5698e74af125f32d1f492b683652c86e728475` | The installed reader from before the seat. Do not copy it over the seated file. |
| `weights/maslow_v0947_00910001_val.safetensors` | `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942` | The locked checkpoint. Already published. It was not overwritten. |
| `weights/maslow_v01166_seated.safetensors` | `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30` | The seated reader. Not in this directory until the training machine publishes it. |
| `weights/maslow_v01110_route.safetensors` | `306635289adfa508ccbfda0880c3575f498aa6113d18264572c6b13ea71abfe6` | The 122,011-parameter route file. Not the seated reader. |
| `weights/maslow_language.safetensors` | `bbbed53d986ac2474ee8ca257cd0f3eac38c484d6f1babb147683fb28cba94a2` | The language transformer. Not the seated reader. |

Commands look for `maslow_v01119_own.safetensors` beside `maslow.exe`, not inside `weights\`. On the training machine that root file is the seated reader. `weights\maslow_v01119_own.safetensors` is the older file. They are different bytes.

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\publish-weights.ps1
```
