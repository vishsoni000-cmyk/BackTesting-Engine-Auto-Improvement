"""Audit the embedded data in a standalone autobacktest journal."""

import argparse
import json
import math
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path


def number(row, field):
    value = row[field]
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{field} must be a finite number, got {value!r}")
    return value


def check(label, actual, expected, tolerance):
    if not math.isclose(actual, expected, rel_tol=0, abs_tol=tolerance):
        raise ValueError(f"{label}: reported {actual!r}, expected {expected!r}")


def audit_run(run):
    capital = number(run, "capital")
    account = run["metrics"]["Account"]
    trades = run["trades"]
    if not isinstance(trades, list):
        raise ValueError("trades must be an array")
    intervals = []
    nets = []
    for i, trade in enumerate(trades, 1):
        try:
            gross = number(trade, "gross")
            net = number(trade, "net")
            check("gross minus fees vs net", net, gross - number(trade, "fees"), 1e-9)
            direction = trade.get("direction", trade.get("tag"))
            if direction not in ("Long", "Short"):
                raise ValueError(f"unknown direction {direction!r}")
            # Earlier journals call entry and exit fills 'buy' and 'sell' on both sides.
            entry = number(trade, "entry_price" if "entry_price" in trade else "buy")
            exit_price = number(trade, "exit_price" if "exit_price" in trade else "sell")
            sign = 1 if direction == "Long" else -1
            check("gross from fills", gross, sign * (exit_price - entry) * number(trade, "qty"), 1e-6)
            start = datetime.fromisoformat(trade["entry"])
            end = datetime.fromisoformat(trade["exit"])
            if end < start:
                raise ValueError("exit precedes entry")
            intervals.append((start, end, i))
            nets.append(net)
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"trade {i}: {exc}") from exc

    intervals.sort()
    for previous, current in zip(intervals, intervals[1:]):
        if current[0] < previous[1]:
            raise ValueError(f"trades {previous[2]} and {current[2]} overlap")

    daily = run["daily"]
    if not isinstance(daily, list) or not daily:
        raise ValueError("daily must contain at least one equity observation")
    equity = [number(day, "equity") for day in daily]
    expected = math.fsum([capital, *nets, number(account, "Open net P&L")])
    check("final daily equity", equity[-1], expected, 0.01)
    if "intraday" in run:
        if not isinstance(run["intraday"], list) or not run["intraday"]:
            raise ValueError("intraday equity must be a nonempty array")
        check("final intraday equity", number(run["intraday"], -1), expected, 0.01)
    if "Net P&L" in account:
        check("final account equity", capital + number(account, "Net P&L"), expected, 0.01)

    returns = []
    previous = capital
    for i, value in enumerate(equity, 1):
        if previous == 0:
            raise ValueError(f"daily return {i} has a zero starting equity")
        returns.append(value / previous - 1)
        previous = value
    deviation = statistics.stdev(returns) if len(returns) > 1 else 0
    ratios = run["metrics"]["Ratios"]
    field = "Sharpe (daily, annualized)"
    if deviation:
        sharpe = math.sqrt(365) * statistics.mean(returns) / deviation
        check(field, number(ratios, field), sharpe, 1e-6)
    elif ratios[field] is not None:
        raise ValueError(f"{field}: expected null for undefined Sharpe")


def audit_report(path):
    html = path.read_text(encoding="utf-8-sig")
    match = re.search(r"<script\b[^>]*>\s*const\s+runs\s*=\s*", html, re.IGNORECASE)
    if not match:
        raise ValueError("missing embedded runs JSON")
    runs, _ = json.JSONDecoder().raw_decode(html, match.end())
    if not isinstance(runs, list) or not runs:
        raise ValueError("runs must be a nonempty array")
    for i, run in enumerate(runs, 1):
        if not isinstance(run, dict):
            raise ValueError(f"run {i} must be an object")
        try:
            audit_run(run)
        except (ValueError, TypeError, KeyError, ArithmeticError) as exc:
            raise ValueError(f"run {i} ({run.get('strategy', 'unnamed')}): {exc}") from exc
    return len(runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    path = parser.parse_args().report
    try:
        count = audit_report(path)
    except (OSError, ValueError) as exc:
        print(f"{path}: audit failed: {exc}", file=sys.stderr)
        return 1
    print(f"{path}: audit passed ({count} {'run' if count == 1 else 'runs'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
