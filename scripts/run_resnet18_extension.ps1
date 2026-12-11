# Exclusive E4 launcher. Default: read-only checks. -Execute remains budget-gated.
param([switch]$Execute)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    $python = Join-Path $root "env\Scripts\python.exe"
    $arguments = @("-B", "-u", "scripts/run_resnet18_extension.py")
    if ($Execute) { $arguments += "--execute" }
    & $python @arguments
    if ($LASTEXITCODE -ne 0) { throw "E4 executor refused or stopped (exit $LASTEXITCODE). Review the 09D resource decision and logs; never bypass budget guards." }
}
finally { Pop-Location }
