# Copies the reader files this repository needs into weights\ and pushes them.
# Run it on the old machine, from any directory:
#   powershell -ExecutionPolicy Bypass -File C:\Users\Jess_\Maslow\scripts\publish-weights.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
New-Item -ItemType Directory -Force -Path (Join-Path $root "weights") | Out-Null
$names = @(
    "maslow_v01119_own.safetensors",
    "maslow_v0947_00910001_val.safetensors",
    "maslow_v0947_reader.safetensors",
    "maslow_v0947_00000001_val.safetensors",
    "maslow_v01110_route.safetensors",
    "maslow_language.safetensors"
)
foreach ($name in $names) {
    $src = Join-Path $root $name
    if (Test-Path $src) {
        Copy-Item $src (Join-Path $root "weights\$name") -Force
        Write-Output "copied $name"
    } else {
        Write-Output "missing $name"
    }
}
if (-not (Test-Path (Join-Path $root "weights\maslow_v01119_own.safetensors"))) {
    throw "the installed reader is not in this folder"
}
git add -- weights
git commit -m "Add the installed reader and the locked checkpoints."
git push origin main
Write-Output "weights pushed"
