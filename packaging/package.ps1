# Assemble a public release zip for edgecase (Windows x86_64).
#
# Usage (PowerShell, from repo root after building):
#   .\packaging\package.ps1            # uses target\release\edgecase.exe + bin\c29_solver.exe
#   $env:EDGE_CASE_SOLVER = "path"; .\packaging\package.ps1   # override solver source
#
# Prerequisites (build first, see README / build.bat):
#   cargo build --release --target x86_64-pc-windows-msvc   # -> target\...\edgecase.exe
#   .\build.bat                                             # -> bin\c29_solver.exe (fatbin)
#
# Output: dist\edgecase-v<VERSION>-windows-x86_64.zip (+ SHA256SUMS).

$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

$HostBin  = "target\x86_64-pc-windows-msvc\release\edgecase.exe"
if (-not (Test-Path $HostBin)) { $HostBin = "target\release\edgecase.exe" }
$Solver = if ($env:EDGE_CASE_SOLVER) { $env:EDGE_CASE_SOLVER } else { "bin\c29_solver.exe" }

$Version = (Select-String -Path Cargo.toml -Pattern '^version = "(.+)"' |
            Select-Object -First 1).Matches[0].Groups[1].Value
$Dist  = "dist"
$Stage = Join-Path $Dist "edgecase-v$Version-windows-x86_64"

if (-not (Test-Path $HostBin)) {
    throw "ERROR: $HostBin not found - run 'cargo build --release --target x86_64-pc-windows-msvc' first."
}
if (-not (Test-Path $Solver)) {
    throw "ERROR: solver '$Solver' not found - run '.\build.bat' first (or set EDGE_CASE_SOLVER)."
}

# The shipped solver must be the multi-arch fatbin, not a single-arch build.
$elf = & cuobjdump --list-elf $Solver 2>$null
if ($elf -match "sm_86|sm_89|sm_120") {
    Write-Output ("solver arches: " + ($elf -join " "))
} else {
    Write-Warning "'$Solver' does not look like the multi-arch fatbin (no sm_86/89/120 ELF sections). Build it with '.\build.bat', or confirm this is intentional."
}

if (Test-Path $Stage) { Remove-Item -Recurse -Force $Stage }
New-Item -ItemType Directory -Force -Path (Join-Path $Stage "bin") | Out-Null

Copy-Item $HostBin (Join-Path $Stage "edgecase.exe")
Copy-Item $Solver (Join-Path $Stage "bin\c29_solver.exe")
# Per-arch tuned builds (build.bat sm_XX): carry arch-specific flags the fatbin
# cannot express; edgecase auto-selects one matching the GPU's compute
# capability at startup (falls back to the fatbin when absent).
Get-ChildItem "bin\c29_solver_sm_*" -ErrorAction SilentlyContinue | ForEach-Object {
    Copy-Item $_.FullName (Join-Path $Stage "bin\$($_.Name)")
}
Copy-Item "config-sample.toml" (Join-Path $Stage "config-sample.toml")
# A zip assembled without the real licence file would ship the wrong terms
# for a BSD-3-Clause product, so this is a hard stop rather than a stub.
if (-not (Test-Path "LICENSE")) {
    Write-Error "LICENSE missing at repo root; refusing to package."
    exit 1
}
Copy-Item "LICENSE" (Join-Path $Stage "LICENSE")
Copy-Item "THIRD_PARTY_NOTICES.md" (Join-Path $Stage "THIRD_PARTY_NOTICES.md")
Copy-Item "README.md" (Join-Path $Stage "README.md")
# Windows installer: install.cmd wraps install.ps1 so a default box (scripts
# disabled) can still run it. Both ship, the README documents install.cmd.
Copy-Item "packaging\install.ps1" (Join-Path $Stage "install.ps1")
Copy-Item "packaging\install.cmd" (Join-Path $Stage "install.cmd")
$Version | Set-Content (Join-Path $Stage "VERSION")

# Note: no strip step - the host binary is MSVC release-built; stripping via
# GNU strip is not applicable and MSVC already omits debug info without /Zi.

$Zip = Join-Path $Dist "edgecase-v$Version-windows-x86_64.zip"
if (Test-Path $Zip) { Remove-Item -Force $Zip }
Compress-Archive -Path $Stage -DestinationPath $Zip

$Hash = (Get-FileHash $Zip -Algorithm SHA256).Hash.ToLower()
$ShaFile = Join-Path $Dist "SHA256SUMS-windows-x86_64.txt"
"$Hash  $(Split-Path $Zip -Leaf)" | Set-Content $ShaFile

Write-Output ""
Write-Output "Packaged: $Zip"
Get-Item $Zip | Format-Table Name, Length
Get-Content $ShaFile