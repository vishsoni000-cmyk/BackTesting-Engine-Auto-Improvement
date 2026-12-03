from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .costs import _nonnegative, _read_config


class DataError(ValueError):
    pass


_TIMESTAMP_UNITS = ("s", "ms", "us")
_DECLARED_UTC = "timestamps declared UTC by user"
_NAIVE_TIMESTAMPS = "timestamps are timezone-naive; timezone not verified"


@dataclass(frozen=True)
class DataQualityReport:
    bar_count: int
    median_bar_spacing: pd.Timedelta | None
    gap_count: int
    gap_share: float
    zero_volume_bars: int


def _parse_timestamps(values, timestamp_unit=None):
    if timestamp_unit is not None and timestamp_unit not in _TIMESTAMP_UNITS:
        raise DataError("timestamp unit must be s, ms or us")
    if pd.api.types.is_numeric_dtype(values) and len(values):
        if timestamp_unit is None:
            raise DataError("Numeric timestamps require explicit units")
        values = pd.to_datetime(values, unit=timestamp_unit, utc=True)
    else:
        values = pd.to_datetime(values)
    return pd.DatetimeIndex(values, name="timestamp")


def load_ohlcv(path: str | Path, *, timestamp_unit=None, tz=None) -> tuple[pd.DataFrame, DataQualityReport]:
    """Load OHLCV with a timestamp index and check consecutive intervals."""
    path = Path(path)
    try:
        if path.suffix.lower() == ".csv":
            df = pd.read_csv(path)
        elif path.suffix.lower() == ".parquet":
            df = pd.read_parquet(path)
        else:
            raise DataError(f"Unsupported OHLCV file extension {path.suffix!r}")
    except (OSError, ImportError, pd.errors.ParserError) as exc:
        raise DataError(f"Could not read OHLCV from {path}") from exc

    missing = {"open", "high", "low", "close", "volume"} - set(df.columns)
    if missing:
        raise DataError(f"Missing OHLCV columns: {missing!r}")
    if "timestamp" in df.columns:
        timestamps = df.pop("timestamp")
    elif isinstance(df.index, pd.DatetimeIndex):
        timestamps = df.index
    else:
        raise DataError("Expected a timestamp column or a DatetimeIndex")

    try:
        df.index = _parse_timestamps(timestamps, timestamp_unit)
        volume = pd.to_numeric(df["volume"])
    except DataError:
        raise
    except (TypeError, ValueError) as exc:
        raise DataError(f"Invalid timestamps or volume in {path}") from exc
    if tz not in (None, "UTC"):
        raise DataError("tz must be UTC")
    if df.index.tz is None:
        if tz == "UTC":
            df.index = df.index.tz_localize("UTC")
            df.attrs["timestamp_assumption"] = _DECLARED_UTC
        else:
            df.attrs["timestamp_assumption"] = _NAIVE_TIMESTAMPS
    if df.index.hasnans:
        raise DataError("Missing timestamps")
    if df.index.has_duplicates:
        raise DataError("Duplicate timestamps")
    if not df.index.is_monotonic_increasing:
        raise DataError("Timestamps must be increasing")

    intervals = df.index[1:] - df.index[:-1]
    median = pd.Series(intervals).median() if len(intervals) else None
    gap_count = int((intervals > median).sum()) if median is not None else 0
    gap_share = gap_count / len(intervals) if len(intervals) else 0.0
    threshold = _nonnegative(_read_config()["max_gap_share"], "max_gap_share")
    if threshold > 1:
        raise ValueError("max_gap_share must be at most 1")
    if gap_share > threshold:
        raise DataError(f"Gap share {gap_share:.2%} exceeds configured limit {threshold:.2%}")

    report = DataQualityReport(len(df), median, gap_count, gap_share, int(volume.eq(0).sum()))
    return df, report
