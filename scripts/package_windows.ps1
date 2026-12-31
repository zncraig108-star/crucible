param(
    [string]$Version = "v0.1.0",
    [string]$WgpuDllPath = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$DistDir = Join-Path $RootDir "dist"
$StageName = "crucible-$Version-windows-x86_64"
$StageDir = Join-Path $DistDir $StageName
$ArchivePath = Join-Path $DistDir "$StageName.zip"
$ExePath = Join-Path $RootDir "crucible.exe"

Push-Location $RootDir
try {
    Write-Host "==> Building Crucible ($Version) for windows-x86_64..."
    & blood build crucible.main --release -o $ExePath
    if ($LASTEXITCODE -ne 0) {
        throw "blood build failed with exit code $LASTEXITCODE"
    }
    if (-not (Test-Path -LiteralPath $ExePath)) {
        throw "Expected executable not found at $ExePath"
    }

    # Locate wgpu_native.dll from explicit parameter or Blood's native archive cache
    if ([string]::IsNullOrWhiteSpace($WgpuDllPath) -or -not (Test-Path -LiteralPath $WgpuDllPath)) {
        $searchRoots = @(
            $env:BLOOD_PKG_CACHE,
            (Join-Path $env:LOCALAPPDATA "blood"),
            (Join-Path $env:APPDATA "blood"),
            (Join-Path $env:USERPROFILE ".blood"),
            (Join-Path $env:USERPROFILE ".cache\blood")
        ) | Where-Object { -not [string]::IsNullOrWhiteSpace($_) -and (Test-Path -LiteralPath $_) }

        foreach ($root in $searchRoots) {
            $hit = Get-ChildItem -Path $root -Filter "wgpu_native.dll" -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($null -ne $hit) {
                $WgpuDllPath = $hit.FullName
                break
            }
        }
    }

    if ([string]::IsNullOrWhiteSpace($WgpuDllPath) -or -not (Test-Path -LiteralPath $WgpuDllPath)) {
        throw "Could not locate wgpu_native.dll to bundle alongside crucible.exe"
    }

    Write-Host "==> Staging portable bundle using $WgpuDllPath..."
    if (Test-Path -LiteralPath $StageDir) { Remove-Item -LiteralPath $StageDir -Recurse -Force }
    if (Test-Path -LiteralPath $ArchivePath) { Remove-Item -LiteralPath $ArchivePath -Force }
    New-Item -ItemType Directory -Force -Path $StageDir | Out-Null

    Copy-Item -LiteralPath $ExePath -Destination (Join-Path $StageDir "crucible.exe") -Force
    Copy-Item -LiteralPath $WgpuDllPath -Destination (Join-Path $StageDir "wgpu_native.dll") -Force

    @"
@echo off
setlocal
cd /d "%~dp0"
"%~dp0crucible.exe" %*
set EXIT_CODE=%ERRORLEVEL%
if not "%EXIT_CODE%"=="0" (
    echo.
    echo Crucible exited with code %EXIT_CODE%.
    pause
)
exit /b %EXIT_CODE%
"@ | Set-Content -LiteralPath (Join-Path $StageDir "Run Crucible.bat") -Encoding ASCII

    @"
@echo off
cd /d "%~dp0"
call "%~dp0Run Crucible.bat" --mode blast_range
"@ | Set-Content -LiteralPath (Join-Path $StageDir "Run Blast Range (Drone + C4).bat") -Encoding ASCII

    @"
@echo off
cd /d "%~dp0"
call "%~dp0Run Crucible.bat" --mode circuit_foundry --pcb-open
"@ | Set-Content -LiteralPath (Join-Path $StageDir "Run Circuit Foundry (PCB Lab).bat") -Encoding ASCII

    @"
Crucible $Version — 3D Multi-Physics Engineering Simulator (Windows x86-64 Portable)
====================================================================================

Quick Start
-----------
1. Extract this entire ZIP folder anywhere on your PC (keep crucible.exe and
   wgpu_native.dll together in the same folder).
2. Double-click "crucible.exe" (or "Run Crucible.bat").
   Note: If Windows SmartScreen warns about an unsigned open-source app, click
   "More info" -> "Run anyway".

Shortcut Launchers Included
---------------------------
- Run Crucible.bat                      (Open Crucible sandbox)
- Run Blast Range (Drone + C4).bat      (Wired 6S quadcopter + electric C4 bunker breach)
- Run Circuit Foundry (PCB Lab).bat     (2D/3D PCB editor + live MNA oscilloscope)

Command-Line Options
--------------------
  crucible.exe --mode <slug>            Modes: open_crucible, circuit_foundry, span_works,
                                        citadel_siege, aero_lab, blast_range, materials_bench
  crucible.exe --overlay <name>         Overlays: pbr, thermal, electrical, stress, aero, blast, xray
  crucible.exe --settings-open          Open live zero-restart Graphics/Physics Settings panel
  crucible.exe --pcb-open               Open 2D/3D PCB Designer panel
  crucible.exe --sim-bench --mode blast_range --steps 80 --detonate
                                        Run headless multi-physics verification benchmark

Zero-Restart Settings & HD Procedural Materials
-----------------------------------------------
Click "Settings" in the top bar to adjust MSAA, Shadow Resolution, Render Scale,
Bloom, Procedural Micro-Detail, and Physics Substeps live with zero restart.
All 13 PBR surface textures are generated mathematically on the GPU (0 KB disk textures).

System Requirements
-------------------
- Windows 10 or Windows 11 (64-bit / x86-64)
- DirectX 12 or Vulkan 1.1+ capable GPU
"@ | Set-Content -LiteralPath (Join-Path $StageDir "README.txt") -Encoding UTF8

    New-Item -ItemType Directory -Force -Path $DistDir | Out-Null
    Compress-Archive -Path $StageDir -DestinationPath $ArchivePath -CompressionLevel Optimal -Force

    Write-Host "==> Smoke-testing portable crucible.exe..."
    $benchOut = & (Join-Path $StageDir "crucible.exe") --sim-bench --mode blast_range --steps 80 --detonate
    if ($LASTEXITCODE -ne 0) {
        throw "Portable crucible.exe smoke test failed with exit code $LASTEXITCODE"
    }
    Write-Host $benchOut

    Write-Host "==> Packaged: $ArchivePath"
    Get-Item -LiteralPath $ArchivePath | Format-Table Name, Length
}
finally {
    Pop-Location
}
