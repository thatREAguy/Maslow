# Weights

These four files are in `weights/` at commit `1c1d4b1`.

| File | Parameters | Role |
|---|---|---|
| `maslow_v01119_own.safetensors` | 70,235 | The installed reader. Current commands open this file. |
| `maslow_v0947_00910001_val.safetensors` | 70,235 | The locked checkpoint. |
| `maslow_v01110_route.safetensors` | 122,011 | The route file. |
| `maslow_language.safetensors` | 84,800 | Watched. Not the seated reader. |

`maslow_v0947_reader.safetensors` and `maslow_v0947_00000001_val.safetensors` were not on the old machine. The locked checkpoint above is the one the commands find first.

On the new machine, copy `weights\maslow_v01119_own.safetensors` back to the repository root before you run a command. The commands look for that name beside `maslow.exe`, not inside `weights\`. Copy the other three the same way if you want the locked check and the route file. The recent experiment copies do not need to move. They were made from the installed file.
