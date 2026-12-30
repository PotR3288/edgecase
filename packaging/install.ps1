# Copyright (c) 2026 PotR3288
# SPDX-License-Identifier: BSD-3-Clause
# edgecase installer (Windows); run from inside an extracted release zip:
#   Expand-Archive edgecase-vX.Y.Z-windows-x86_64.zip
#   cd edgecase-vX.Y.Z-windows-x86_64
#   .\install.cmd        (or: powershell -ExecutionPolicy Bypass -File .\install.ps1)
#
# What it does (and nothing else):
#   1. copies edgecase.exe into $env:EDGECASE_PREFIX (default: $HOME\edgecase);
#   2. copies bin\ (fatbin + per-arch solvers) beside it;
#   3. copies LICENSE and THIRD_PARTY_NOTICES.md (required attribution; the zip
#      always carries both, so a missing one is an error, not a warning);
#   4. copies config-sample.toml as a reference; it is not installed as
#      config.toml, which the wizard writes.
#
# Uninstall: Remove-Item -Recurse -Force $env:EDGECASE_PREFIX (default $HOME\edgecase)

$ErrorActionPreference = "Stop"

$Prefix = if ($env:EDGECASE_PREFIX) { $env:EDGECASE_PREFIX } else { Join-Path $HOME "edgecase" }
$Src = $PSScriptRoot

$HostBin = Join-Path $Src "edgecase.exe"
if (-not (Test-Path $HostBin)) { throw "ERROR: $HostBin not found - run the installer from inside the extracted zip." }

$Solver = Join-Path $Src "bin\c29_solver.exe"
if (-not (Test-Path $Solver)) { throw "ERROR: $Solver not found - the zip is incomplete." }

New-Item -ItemType Directory -Force -Path (Join-Path $Prefix "bin") | Out-Null
Copy-Item $HostBin (Join-Path $Prefix "edgecase.exe") -Force
Copy-Item $Solver (Join-Path $Prefix "bin\c29_solver.exe") -Force

# Per-arch tuned builds travel beside the fatbin; edgecase selects one by the
# card's compute capability and falls back to the fatbin when absent.
Get-ChildItem (Join-Path $Src "bin\c29_solver_sm_*.exe") -ErrorAction SilentlyContinue | ForEach-Object {
    Copy-Item $_.FullName (Join-Path $Prefix ("bin\" + $_.Name)) -Force
}

# Attribution that must accompany the binaries (BSD-3-Clause and Apache-2.0).
foreach ($name in @("LICENSE", "THIRD_PARTY_NOTICES.md")) {
    $path = Join-Path $Src $name
    if (-not (Test-Path $path)) {
        throw "ERROR: $name not found in $Src - run the installer from inside the extracted release zip."
    }
    Copy-Item $path (Join-Path $Prefix $name) -Force
}

Copy-Item (Join-Path $Src "config-sample.toml") (Join-Path $Prefix "config-sample.toml") -Force

Write-Output ""
Write-Output "Installed to $Prefix. Next steps:"
Write-Output "  1. cd $Prefix; .\edgecase.exe --wizard    # asks pool/node + wallet, writes config.toml here"
Write-Output "  2. .\edgecase.exe --check                 # verify driver, GPUs, solver and endpoint"
Write-Output "  3. .\edgecase.exe                         # mine"
Write-Output "  Run elevated (Run as administrator) if you want large pages; without it mining works at a lower rate."
