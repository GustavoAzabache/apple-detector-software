# Durable sequential launcher. Run from PowerShell; no parallel training or Test.
param([switch]$CheckOnly)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    $python = Join-Path $root "env\Scripts\python.exe"
    if (-not (Test-Path $python)) { throw "Missing virtual environment: $python" }
    $arguments = @("-B", "-u", "scripts/run_thesis_training.py")
    if ($CheckOnly) { $arguments += "--check-only" }
    & $python @arguments
    if ($LASTEXITCODE -ne 0) { throw "Thesis executor stopped (exit $LASTEXITCODE). Inspect training_runs.csv and per-run console logs before continuing." }
}
finally {
    Pop-Location
}
