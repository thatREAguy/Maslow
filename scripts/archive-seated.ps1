# Archives the seated file that closed step 4.
# It does not replace the pre-seat file in weights\, and it does not touch the locked checkpoint.
# Run from the repository:
#   powershell -ExecutionPolicy Bypass -File .\scripts\archive-seated.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$seatedName = "maslow_v01119_own.safetensors"
$lockedName = "maslow_v0947_00910001_val.safetensors"
$seatedHash = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30"
$lockedHash = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942"
$seated = Join-Path $root $seatedName
$locked = Join-Path $root $lockedName
if (-not (Test-Path $seated)) { throw "the seated file is not beside the source" }
if (-not (Test-Path $locked)) { throw "the locked checkpoint is not beside the source" }
$gotSeated = (Get-FileHash -Algorithm SHA256 $seated).Hash.ToLower()
$gotLocked = (Get-FileHash -Algorithm SHA256 $locked).Hash.ToLower()
if ($gotSeated -ne $seatedHash) { throw "the seated file is not the step 4 checkpoint" }
if ($gotLocked -ne $lockedHash) { throw "the locked checkpoint is not the recorded file" }
if ($gotSeated -eq $gotLocked) { throw "the two files are the same bytes" }
New-Item -ItemType Directory -Force -Path (Join-Path $root "weights") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $root "archive") | Out-Null
$dest = Join-Path $root "weights\maslow_v01166_seated.safetensors"
Copy-Item $seated $dest
$copied = (Get-FileHash -Algorithm SHA256 $dest).Hash.ToLower()
if ($copied -ne $seatedHash) { throw "the archive copy does not match" }
$note = @"
seated file maslow_v01166_seated.safetensors
seated sha256 $seatedHash
locked file $lockedName
locked sha256 $lockedHash
hashes differ true
locked file not overwritten true
pre-seat weights file not replaced true
"@
Set-Content -Path (Join-Path $root "archive\HASHES.txt") -Value $note -Encoding ascii
Write-Output "archived maslow_v01166_seated.safetensors"
Write-Output $note
