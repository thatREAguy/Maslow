# Weights

These four files are in `weights/` at commit `1c1d4b1`. They are Apache-2.0, the same license as the source. They are the reader from before the v0.10.163 seat.

| File | Parameters | Role |
|---|---|---|
| `maslow_v01119_own.safetensors` | 70,235 | The installed reader before `peak` was seated. |
| `maslow_v0947_00910001_val.safetensors` | 70,235 | The locked checkpoint. It was not overwritten. |
| `maslow_v01110_route.safetensors` | 122,011 | The route file. |
| `maslow_language.safetensors` | 84,800 | The language transformer. Not the seated reader. |

On the training machine, `eight` closed phase 1 after `maslow_v01163_peak.safetensors` replaced the installed file. Those seated bytes are not in this directory yet. The locked checkpoint above is still the one the commands find first when they look for v0.9.4.7.

`maslow_v0947_reader.safetensors` and `maslow_v0947_00000001_val.safetensors` were not on the old machine.

Commands look for `maslow_v01119_own.safetensors` beside `maslow.exe`, not inside `weights\`. Copy it back to the repository root before a command. Copy the other three the same way if you want the locked check and the route file.