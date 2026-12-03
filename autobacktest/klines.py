"""Convert Binance kline CSVs to standard OHLCV CSVs."""

import csv
from pathlib import Path

import pandas as pd

if __package__:
    from .data import DataError, _TIMESTAMP_UNITS, _parse_timestamps
else:
    from data import DataError, _TIMESTAMP_UNITS, _parse_timestamps


def convert_klines(in_csv, out_csv, unit):
    if unit not in _TIMESTAMP_UNITS:
        raise DataError("timestamp unit must be s, ms or us")
    rows = []
    timestamps = []
    with Path(in_csv).open(encoding="utf-8-sig", newline="") as source:
        for line, row in enumerate(csv.reader(source), 1):
            if len(row) != 12:
                raise DataError(f"Expected 12 kline columns on line {line}")
            header = row[0].strip().lower().replace("_", "").replace(" ", "")
            if line == 1 and header in ("opentime", "timestamp", "opentimestamp"):
                continue
            try:
                timestamps.append(int(row[0]))
            except ValueError as exc:
                raise DataError(f"Invalid kline timestamp on line {line}") from exc
            rows.append(row[1:6])

    index = _parse_timestamps(pd.Series(timestamps, dtype="int64"), unit)
    with Path(out_csv).open("w", encoding="utf-8", newline="") as destination:
        writer = csv.writer(destination)
        writer.writerow(("timestamp", "open", "high", "low", "close", "volume"))
        writer.writerows((stamp.isoformat(), *row) for stamp, row in zip(index, rows))
