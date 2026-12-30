# Structure

| Folder | What is in it |
|---|---|
| `ecg_guardian/` | The modules: labels, measurements, models, combination, sure or not sure, agent |
| `scripts/` | One script per experiment. It says at the top what it does, how to run it and what it saves |
| `tests/` | The tests, one file per module |
| `ecg_api/` | A small web service that returns the measurements of one ECG |
| `skills/`, `knowledge/` | The written rules for the agent |
| `web/` | Pages that show an agent run live |
| `literature/` | The papers we read |
| `.kiro/specs/ecg-guardian/` | Requirements, design and tasks |
| `data/`, `results/` | Probabilities and results. Not in git |

## Rules

- The 17 findings are defined once, in `ecg_guardian/agent_findings.py`.
- Calculations go into `ecg_guardian/`, with a test. Scripts load data, call them and save the output.
- When the code and the spec disagree, correct the spec first, then the code.
