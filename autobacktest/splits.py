"""Chronological splits and per-run test access counts."""

import json
import os
from contextlib import contextmanager
from numbers import Integral
from pathlib import Path
from tempfile import NamedTemporaryFile

if os.name == "nt":
    import msvcrt
else:
    import fcntl

if __package__:
    from .spec import AssumptionsLedger
else:
    from spec import AssumptionsLedger


@contextmanager
def _access_lock(path):
    # Keep the lock on a separate file so replacing the counter preserves the lock.
    with path.open("a+b") as lock:
        if os.name == "nt":
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        yield


def _increment_test_access(run_id, access_dir=None):
    if access_dir is None:
        if not isinstance(run_id, str) or not run_id or Path(run_id).name != run_id or run_id in {".", ".."}:
            raise ValueError("Set df.attrs['run_id'] to a run directory name before accessing test data")
        access_dir = Path("runs") / run_id
    path = access_dir / "test_access.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with _access_lock(path.with_name(".test_access.lock")):
        try:
            count = json.loads(path.read_text(encoding="utf-8"))["count"]
        except FileNotFoundError:
            count = 0
        output = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
        temporary_path = Path(output.name)
        try:
            with output:
                json.dump({"count": count + 1}, output)
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def get_split(df, name, *, access_dir=None):
    """Split usable rows 60/20/20 with two purge gaps and log test access by run ID.

    Set df.attrs['purge_bars'] to override 20 and df.attrs['run_id'] for test access.
    """
    if name not in {"train", "validation", "test"}:
        raise ValueError(f"Unknown split: {name!r}")
    if "purge_bars" in df.attrs:
        gap = df.attrs["purge_bars"]
    else:
        gap = 20
        ledger = df.attrs.setdefault("assumptions_ledger", AssumptionsLedger())
        ledger.entries["splits.purge_bars"] = gap
    if isinstance(gap, bool) or not isinstance(gap, Integral) or gap < 0:
        raise ValueError("purge_bars must be a non-negative integer")
    usable = len(df) - 2 * gap
    if usable < 3:
        raise ValueError("Too few bars for three splits and two purge gaps")

    ordered = df.sort_values("timestamp", kind="stable") if "timestamp" in df.columns else df.sort_index(kind="stable")
    timestamps = ordered["timestamp"] if "timestamp" in ordered.columns else ordered.index
    if not timestamps.is_unique or timestamps.isna().any():
        raise ValueError("Bars must have unique, non-null timestamps")
    train_end = usable * 3 // 5
    validation_end = usable * 4 // 5 + gap
    bounds = {
        "train": slice(0, train_end),
        "validation": slice(train_end + gap, validation_end),
        "test": slice(validation_end + gap, len(ordered)),
    }
    result = ordered.iloc[bounds[name]].copy()
    if name == "test":
        _increment_test_access(df.attrs.get("run_id"), access_dir)
    return result
