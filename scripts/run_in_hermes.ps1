# Install the ECG plugin into this project's Hermes home, then run a Python script in the Hermes environment.
# Set HERMES_AGENT_DIR if your Hermes clone is not at ~/dev/hermes-agent.
#
# Usage:  ./scripts/run_in_hermes.ps1 scripts/smoke_hermes.py
#         ./scripts/run_in_hermes.ps1 scripts/run_hermes.py --cache <file> --run <name> --limit 5

$ErrorActionPreference = "Stop"
$project = Split-Path -Parent $PSScriptRoot
$agentDir = if ($env:HERMES_AGENT_DIR) { $env:HERMES_AGENT_DIR } else { Join-Path $HOME "dev\hermes-agent" }
$py = Join-Path $agentDir ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "Hermes Python not found at $py. See scripts/hermes.ps1 for how to install Hermes." }
if (-not (Test-Path (Join-Path $project ".hermes\.env"))) { throw "Missing .hermes\.env. Create it with one line: GEMINI_API_KEY=<your key>" }

if (-not (Test-Path (Join-Path $project ".hermes\plugins\google"))) { throw "The Google plugin for Hermes is missing. Run once: ./scripts/hermes.ps1 plugins install google" }

$env:HERMES_HOME = Join-Path $project ".hermes"
$env:HERMES_REPO = $agentDir
& $py (Join-Path $PSScriptRoot "install_plugin.py")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $py @args
exit $LASTEXITCODE
