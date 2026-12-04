import sqlite3

import pandas as pd
import pytest

from autobacktest.research import ResearchSample


def test_holdout_dates_and_access_log(tmp_path):
    bars = pd.DataFrame(dict(timestamp=pd.date_range("2024-01-01", periods=200, tz="UTC"),
                             open=100., high=102., low=98., close=101., volume=5.))
    path = tmp_path / "trials.sqlite3"
    sample = ResearchSample(bars, path)
    dev = sample.development()
    assert len(dev) == 160
    dev.loc[0, "open"] = 0.
    assert sample.development().open.iloc[0] == 100.
    sample.record_trial({"rule":"fixed"}, {"profit": 1.})
    def exam(data):
        assert data.timestamp.min() > dev.timestamp.max()
        return {"bars": len(data)}
    assert sample.final_exam({"rule":"fixed"}, exam) == {"bars":40}
    with sqlite3.connect(path) as db:
        assert [row[0] for row in db.execute("select kind from research_events order by id")] == [
            "development", "final_exam_opened", "final_exam_completed"]
    with pytest.raises(ValueError):
        ResearchSample(bars, path, fraction=.05)
