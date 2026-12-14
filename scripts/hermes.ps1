# Run Hermes with this project's settings (HERMES_HOME = .hermes in the repo).
# Hermes itself is a git clone outside the project (tag v1.0.4) with its own Python 3.14 venv.
# Set HERMES_AGENT_DIR if your clone is not at ~/dev/hermes-agent.
#
# Usage:  ./scripts/hermes.ps1                 (interactive chat)
#         ./scripts/hermes.ps1 chat -q "..."   (one question, no chat)
#         ./scripts/hermes.ps1 config          (any other hermes command)

$ErrorActionPreference = "Stop"
$project = Split-Path -Parent $PSScriptRoot
$agentDir = if ($env:HERMES_AGENT_DIR) { $env:HERMES_AGENT_DIR } else { Join-Path $HOME "dev\hermes-agent" }
$hermes = Join-Path $agentDir ".venv\Scripts\hermes.exe"

if (-not (Test-Path $hermes)) {
    throw "Hermes not found at $hermes. Clone it: git clone --branch v1.0.4 --depth 1 https://github.com/NousResearch/hermes-agent.git, then run 'uv sync --frozen' inside it."
}
if (-not (Test-Path (Join-Path $project ".hermes\.env"))) {
    throw "Missing .hermes\.env. Create it with one line: GEMINI_API_KEY=<your key>"
}

$env:HERMES_HOME = Join-Path $project ".hermes"
& $hermes @args
exit $LASTEXITCODE
