"""Where the API gets signals: PTB-XL records on disk, by ecg_id."""

import json

import numpy as np

from ecg_guardian.config import CACHE_DIR
from ecg_guardian.labels import load_metadata
from ecg_guardian.signals import read_record


class PtbxlSource:
    """PTB-XL by ecg_id. Quality thresholds come from training folds (cached by scripts/run_feasibility.py)."""

    def __init__(self):
        self.db = load_metadata()
        path = CACHE_DIR / "quality_thresholds.json"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: run scripts/run_feasibility.py once to compute it")
        self.quality_thr = json.loads(path.read_text())

    def fold(self, ecg_id: int) -> int | None:
        return int(self.db.at[ecg_id, "strat_fold"]) if ecg_id in self.db.index else None

    def signals(self, ecg_id: int) -> tuple[np.ndarray, np.ndarray]:
        row = self.db.loc[ecg_id]
        return read_record(row["filename_lr"]), read_record(row["filename_hr"])
