import pandas as pd
from ingest import collector
from ingest.inspect_data import timeframes


def test_event_partition_and_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(collector, "DATA", tmp_path)
    buf = collector.PartBuffer("depth","BTCUSDT")
    for t in ("2026-11-01 23:59:59Z","2026-11-02 00:00:00Z"):
        buf.add(dict(ts=int(pd.Timestamp(t).timestamp()*1000),bid_usd=5000,ask_usd=4080))
    assert buf.flush() == 2 and buf.flush() == 0
    parts = sorted(tmp_path.rglob("*.parquet"))
    assert [p.parent.name for p in parts] == ["date=2026-11-01","date=2026-11-02"]
    row = pd.read_parquet(parts[0]).iloc[0]
    assert round((row.bid_usd-row.ask_usd)/(row.bid_usd+row.ask_usd),4) == 0.1013


def test_complete_context_bars():
    bars = pd.DataFrame({"open":[10,11,12,13],"high":[12,13,14,15],"low":[9,10,11,12],
                         "close":[11,12,13,14],"volume":[1,2,3,4]},
                        index=pd.date_range("2026-11-01", periods=4, freq="5min", tz="UTC"))
    result = timeframes(bars,15)
    assert len(result) == 1 and result.iloc[0].tolist() == [10,14,9,13,6]
