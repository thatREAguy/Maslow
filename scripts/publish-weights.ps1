# Publishes the seated reader under its own name.
# It does not replace weights\maslow_v01119_own.safetensors.
# That file is the reader from before the seat.
# Run it from the repository root on the machine that has the seated file:
#   powershell -ExecutionPolicy Bypass -File .\scripts\publish-weights.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
New-Item -ItemType Directory -Force -Path (Join-Path $root "weights") | Out-Null

function File-Sha256([string]$path) {
    return (Get-FileHash -Algorithm SHA256 -Path $path).Hash.ToLower()
}

$seatedHash = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30"
$lockedHash = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942"
$own = Join-Path $root "maslow_v01119_own.safetensors"
$locked = Join-Path $root "maslow_v0947_00910001_val.safetensors"
if (-not (Test-Path $own)) { throw "the installed reader is not beside the repository" }
if ((File-Sha256 $own) -ne $seatedHash) { throw "the installed reader is not the seated file" }
if (-not (Test-Path $locked)) { throw "the locked checkpoint is not beside the repository" }
if ((File-Sha256 $locked) -ne $lockedHash) { throw "the locked checkpoint hash moved" }

Copy-Item $own (Join-Path $root "weights\maslow_v01166_seated.safetensors") -Force
Write-Output "copied seated file as weights\maslow_v01166_seated.safetensors"
$publishedLocked = Join-Path $root "weights\maslow_v0947_00910001_val.safetensors"
if (-not (Test-Path $publishedLocked) -or (File-Sha256 $publishedLocked) -ne $lockedHash) {
    Copy-Item $locked $publishedLocked -Force
    Write-Output "copied locked checkpoint"
} else {
    Write-Output "locked checkpoint already held"
}

git add -- weights/maslow_v01166_seated.safetensors weights/maslow_v0947_00910001_val.safetensors
Write-Output "staged. review the staged files, then commit on a branch and open a pull request. nothing was committed or pushed."
foreach ($file in @("weights/maslow_v01166_seated.safetensors", "weights/maslow_v0947_00910001_val.safetensors")) {
    $state = git status --short -- $file
    if ($state) { Write-Output "staged $file" } else { Write-Output "unchanged $file, already published" }
}
