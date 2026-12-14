"""ECG Tools API (FastAPI). Run: uv run uvicorn ecg_api.app:create_default_app --factory --port 8765

GET /ecg/{ecg_id}/quality | rhythm | intervals | morphology -> {"ecg_id", "section", "measurements": [...]}

Fold 10 is the one-time test set: locked (403) unless ECG_API_ALLOW_TEST_FOLD=1, so no skill edit,
debugging session or agent run can look at it by accident.
"""

import os
from collections import OrderedDict
from typing import Literal, Protocol

import numpy as np
from fastapi import FastAPI, HTTPException

from .extract import extract

Section = Literal["quality", "rhythm", "intervals", "morphology"]
DEV_FOLDS = frozenset(range(1, 10))      # 1-8 training, 9 validation
CACHE_RECORDS = 256


class RecordSource(Protocol):
    quality_thr: dict

    def fold(self, ecg_id: int) -> int | None: ...

    def signals(self, ecg_id: int) -> tuple[np.ndarray, np.ndarray]: ...


def create_app(source: RecordSource, allowed_folds: set[int] | frozenset[int] = DEV_FOLDS) -> FastAPI:
    app = FastAPI(title="ECG Tools API", version="0.1.0",
                  description="Exact 12-lead ECG measurements, each with its guideline limit and source.")
    cache: OrderedDict[int, dict] = OrderedDict()           # ecg_id -> all sections, most recent last

    def record(ecg_id: int) -> dict:
        fold = source.fold(ecg_id)
        if fold is None:
            raise HTTPException(404, f"no ECG with id {ecg_id}")
        if fold not in allowed_folds:
            raise HTTPException(403, f"ECG {ecg_id} is in fold {fold}, which this server does not serve")
        if ecg_id not in cache:
            cache[ecg_id] = extract(*source.signals(ecg_id), source.quality_thr)
            if len(cache) > CACHE_RECORDS:
                cache.popitem(last=False)
        cache.move_to_end(ecg_id)
        return cache[ecg_id]

    @app.get("/ecg/{ecg_id}/{section}")
    def get_section(ecg_id: int, section: Section) -> dict:
        """One section of measurements for one ECG."""
        return {"ecg_id": ecg_id, "section": section, "measurements": record(ecg_id)[section]}

    return app


def create_default_app() -> FastAPI:
    from .source import PtbxlSource
    folds = DEV_FOLDS | {10} if os.environ.get("ECG_API_ALLOW_TEST_FOLD") == "1" else DEV_FOLDS
    return create_app(PtbxlSource(), allowed_folds=folds)
