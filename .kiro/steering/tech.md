# Tech

- **Language:** Python 3.12 or newer. The packages are in `pyproject.toml`.
- **Models:** PyTorch (CNN, ECGFounder), XGBoost, SciPy and scikit-learn (combination, split by patient).
- **Data:** PTB-XL and the ECGFounder weights are outside the repository. Set `PTBXL_DIR`, `ECG_CACHE_DIR` and `ECGFOUNDER_WEIGHTS` if they are not in `C:/data`.
- **Agent:** Hermes Agent v1.0.4, cloned outside this project, with its own Python environment. Never edit its files.
- **Keys:** in `.env` and `.hermes/.env`. Both are ignored by git. Never print or commit a key.

## Commands (Windows, from the project folder)

| What | Command |
|---|---|
| Tests | `.venv/Scripts/python.exe -m pytest -q` |
| ECGFounder | `.venv/Scripts/python.exe scripts/run_ecgfounder.py` |
| XGBoost | `.venv/Scripts/python.exe scripts/run_xgboost_agent.py` |
| Main result | `.venv/Scripts/python.exe scripts/run_autonomy.py` |

On a computer with a GPU, do not use `uv run`: it replaces the GPU version of PyTorch with the CPU version.

## Rules

- Scripts that call a paid model need a cost limit (`--max-cost`).
- A test must not need a key or the internet. Skip it if it needs PTB-XL and the data is missing.
- Fix random seeds, and choose settings before looking at fold 9.
