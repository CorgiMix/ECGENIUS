# Installs the ECG plugin into Hermes, switches it on, and runs the smoke test.
$project = Split-Path -Parent $PSScriptRoot
$hermesRepo = "C:\KIRO-project\hermes-agent"
$env:HERMES_HOME = "C:\KIRO-project\hermes-home"
$env:HERMES_REPO = $hermesRepo

Set-Location $hermesRepo
. .\activate.ps1

$py = $env:PYTHON
if (-not $py) {
    foreach ($c in @("$hermesRepo\.venv\Scripts\python.exe", "$hermesRepo\venv\Scripts\python.exe")) {
        if (Test-Path $c) { $py = $c; break }
    }
}
if (-not $py) { $py = "python" }
Write-Host "Hermes Python: $py"

& $py "$project\scripts\install_plugin.py"
hermes plugins enable ecg_tools
hermes config set tools.tool_search.enabled off
& $py "$project\scripts\smoke_hermes.py"
