"""Chronological research snapshots with an append-only record of final exams."""
import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

import pandas as pd

from .journal import check_sample
from .ohlcv import validate_ohlcv


def data_hash(bars):
    columns = ["timestamp", "open", "high", "low", "close", "volume"]
    values = pd.util.hash_pandas_object(bars[columns], index=False)
    return hashlib.sha256(values.to_numpy(dtype="<u8").tobytes()).hexdigest()


class ResearchSample:
    def __init__(self, bars, registry, fraction=.2):
        bars = validate_ohlcv(bars)
        check_sample(bars.timestamp)
        if not .2 <= fraction <= .25:
            raise ValueError("Reserve between 20% and 25% for the final exam.")
        cut = int(len(bars) * (1-fraction))
        self.__development = bars.iloc[:cut].copy()
        self.__exam = bars.iloc[cut:].copy()
        self.digest = data_hash(bars)
        self.registry = registry

    def development(self):
        return self.__development.copy()

    def _event(self, kind, config, results=None):
        with closing(sqlite3.connect(self.registry)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS research_events
                       (id INTEGER PRIMARY KEY, created TEXT, dataset TEXT,
                        kind TEXT, config TEXT, results TEXT)""")
            cursor = db.execute("INSERT INTO research_events VALUES(NULL,?,?,?,?,?)",
                                (datetime.now(timezone.utc).isoformat(), self.digest, kind,
                                 json.dumps(config, sort_keys=True, allow_nan=False),
                                 json.dumps(results, allow_nan=False)))
            return cursor.lastrowid

    def record_trial(self, config, metrics):
        return self._event("development", config, metrics)

    def final_exam(self, frozen_config, evaluate):
        access = self._event("final_exam_opened", frozen_config)
        metrics = evaluate(self.__exam.copy())
        self._event("final_exam_completed", {"access":access}, metrics)
        return metrics
