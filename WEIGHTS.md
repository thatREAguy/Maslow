# Weights

The source is in this repository. The weight files are not, until the old machine runs `scripts/publish-weights.ps1`.

The file the current commands open is `weights/maslow_v01119_own.safetensors`. It is the installed reader: one block, a 32-byte window, 70,235 parameters. Copy it back to the repository root on the new machine before `cargo build --release`. The commands look for that name in the directory where you run `maslow.exe`, not inside `weights\`.

The locked checkpoint, when it is present, is one of:

- `maslow_v0947_00910001_val.safetensors`
- `maslow_v0947_reader.safetensors`
- `maslow_v0947_00000001_val.safetensors`

`maslow_v01110_route.safetensors` is the 122,011-parameter route file. `maslow_language.safetensors` is watched and is not the seated reader. The recent experiment copies are made from the installed file. They are not required to continue.
