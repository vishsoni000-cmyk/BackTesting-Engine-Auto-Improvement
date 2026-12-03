import csv
import json
import shutil
from contextlib import chdir
from math import sqrt
from pathlib import Path
from uuid import uuid4

import pandas as pd
import pytest

from autobacktest import cli
from autobacktest.costs import _read_config, net_cost
from autobacktest.data import DataError, load_ohlcv
from autobacktest.engine import run_backtest
from autobacktest.klines import convert_klines
from autobacktest.metrics import compute_metrics
from autobacktest.spec import StrategySpec, UnsupportedError


@pytest.fixture
def workspace():
    path = Path(__file__).resolve().parents[1] / f".p6b-test-{uuid4().hex}"
    path.mkdir()
    try:
        with chdir(path):
            yield path
    finally:
        shutil.rmtree(path)


def _spec(**changes):
    values = {
        "instrument": "TEST",
        "market": "perp",
        "timeframe": "1h",
        "data_range": {"start": "2024-01-01", "end": "2024-02-01"},
        "entry": {"mode": "all", "conditions": [
            {"left": {"col": "volume"}, "op": ">", "right": 0},
        ]},
        "exit": {"sl": None, "tp": None, "trailing": None, "time_stop": 2},
        "sizing": {"fixed_qty": 2},
        "session_filter": None,
        "max_positions": 1,
        **changes,
    }
    return {**values, "sources": dict.fromkeys(values, "user_stated")}


def _bars(index, prices, volume):
    return pd.DataFrame(
        {**dict.fromkeys(("open", "high", "low", "close"), prices), "volume": volume},
        index=pd.DatetimeIndex(index, name="timestamp"),
    )


@pytest.mark.parametrize(("side", "sign"), [("long", 1), ("short", -1)])
def test_funding_for_a_round_trip(workspace, side, sign):
    index = pd.date_range("2024-01-01", periods=4, freq="h", tz="UTC")
    bars = _bars(index, [90, 100, 120, 110], [1, 0, 0, 0])
    path = workspace / "funding.csv"
    pd.DataFrame({
        "timestamp": [index[3], index[2], index[0], index[1] + pd.Timedelta(minutes=30), index[1]],
        "rate": [1, -0.005, 1, 0.01, 0.01],
    }).to_csv(path, index=False)
    rates, _ = cli._load_funding(path, None, None)
    spec = _spec()
    spec["entry"]["side"] = side
    trades, equity = run_backtest(
        StrategySpec.from_dict(spec), bars, dict(_read_config(), funding_rates=rates),
        initial_capital=1000,
    )
    trade = trades.iloc[0]
    # Two charges of 2 at 100 and a credit of 1.2 at 120.
    assert trade["funding_cost"] == pytest.approx(sign * 2.8)
    assert trade["gross_pnl"] == sign * 20
    assert trade["net_pnl"] == pytest.approx(sign * 17.2)
    assert equity["equity"].tolist() == pytest.approx([1000, 1000 - sign * 2, 1000 + sign * 37.2,
                                                       1000 + sign * 17.2])
    metrics = compute_metrics(trades, equity)
    assert metrics["funding_cost"]["value"] == pytest.approx(sign * 2.8)
    assert metrics["fees"]["value"] == 0


def test_crypto_percent_fee_per_side():
    config = _read_config("crypto")
    assert all(value == 0 for key, value in config.items()
               if key.endswith("_rate") and not key.startswith("fee_"))
    config.update(fee_maker_rate=0.001, fee_taker_rate=0.002, slippage_value=0.003)
    trade = {"side": "short", "qty": 2, "entry_price": 100, "exit_price": 90,
             "execution": {"entry": "maker", "exit": "taker"}}
    costs = net_cost(trade, config)
    assert costs["fees"] == pytest.approx(0.56)
    assert costs["slippage"] == pytest.approx(1.14)
    assert costs["total"] == pytest.approx(1.70)
    del trade["execution"]
    assert net_cost(trade, config)["fees"] == pytest.approx(0.76)


def test_run_guards_and_assumptions(workspace, monkeypatch, capsys):
    runs = workspace / "runs"
    monkeypatch.setattr(cli, "_RUNS", runs)
    zero_costs = cli._read_config()
    monkeypatch.setattr(cli, "_read_config", lambda _profile: zero_costs.copy())
    spec_path = workspace / "spec.json"
    spec_path.write_text(json.dumps(_spec()), encoding="utf-8")
    data_path = workspace / "bars.csv"
    index = pd.date_range("2024-01-01", periods=200, freq="h")
    _bars(index, 100, 1).to_csv(data_path)
    args = ["run", str(spec_path), str(data_path), "--capital", "1000", "--costs", "crypto"]
    with pytest.raises(SystemExit):
        cli.main(args)
    assert "--periods-per-year" in capsys.readouterr().err
    args.extend(["--periods-per-year", "365"])
    with pytest.raises(SystemExit):
        cli.main(args)
    assert "--allow-zero-costs" in capsys.readouterr().err
    assert not runs.exists()

    assert cli.main([*args, "--allow-zero-costs"]) == 0
    run = runs / capsys.readouterr().out.strip()
    ledger = {row["field"]: row for row in json.loads((run / "assumptions.json").read_text())}
    assert ledger["timestamps"]["value"] == "timestamps are timezone-naive; timezone not verified"
    assert ledger["execution.entry"] == {"field": "execution.entry", "value": "taker",
                                         "source": "default_assumed"}
    assert ledger["execution.exit"]["value"] == "taker"
    assert "Leverage and liquidation are not modelled" in ledger["sizing.leverage"]["value"]
    warnings = ["COSTS ARE ZERO: net equals gross", "funding NOT modelled; results exclude funding"]
    assert [ledger["costs.warning"]["value"], ledger["funding"]["value"]] == warnings
    assert (run / "report.md").read_text().splitlines()[:2] == warnings
    assert json.loads((run / "metrics.json").read_text())["funding_modelled"] is False
    assert pd.read_csv(run / "trades.csv")["funding_cost"].isna().all()

    funding_path = workspace / "funding.csv"
    funding_path.write_text("timestamp,rate\n2024-01-01T01:00:00+00:00,0.01\n", encoding="utf-8")
    assert cli.main([*args, "--allow-zero-costs", "--funding", str(funding_path), "--tz", "UTC"]) == 0
    funded_run = runs / capsys.readouterr().out.strip()
    metrics = json.loads((funded_run / "metrics.json").read_text())
    assert metrics["funding_modelled"] is True
    assert metrics["train"]["funding_cost"] == 2
    assert metrics["train"]["fees"] == 0
    report = (funded_run / "report.md").read_text()
    assert report.splitlines()[0] == warnings[0]
    assert warnings[1] not in report
    assert "timestamps declared UTC by user" in report


def test_annualization_uses_utc_days():
    index = pd.date_range("2024-01-01 19:00", periods=4, freq="12h", tz="Asia/Kolkata")
    equity = pd.DataFrame({"equity": [105, 110, 99, 102], "exposed": False}, index=index)
    equity.attrs["initial_capital"] = 100
    trades = pd.DataFrame(columns=["net_pnl", "gross_pnl", "r_multiple", "cost_items"])
    daily_returns = pd.Series([0.05, 99 / 105 - 1, 102 / 99 - 1])
    expected = daily_returns.mean() / daily_returns.std()
    for periods in (252, 365):
        result = compute_metrics(trades, equity, periods_per_year=periods)
        assert result["sharpe"]["value"] == pytest.approx(sqrt(periods) * expected)
        downside = sqrt((daily_returns.clip(upper=0) ** 2).mean())
        assert result["sortino"]["value"] == pytest.approx(sqrt(periods) * daily_returns.mean() / downside)


def test_explicit_timestamp_units_and_utc_declaration(workspace):
    index = pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC", name="timestamp")
    for unit, divisor in (("ms", 1_000_000), ("us", 1_000)):
        path = workspace / f"{unit}.csv"
        bars = _bars(index, 100, 1).reset_index()
        bars["timestamp"] = [stamp.value // divisor for stamp in index]
        bars.to_csv(path, index=False)
        loaded, _ = load_ohlcv(path, timestamp_unit=unit)
        assert loaded.index.tolist() == index.tolist()
        with pytest.raises(DataError, match="Numeric timestamps require explicit units"):
            load_ohlcv(path)

    path = workspace / "naive.csv"
    _bars(index.tz_localize(None), 100, 1).to_csv(path)
    declared, _ = load_ohlcv(path, tz="UTC")
    _, equity = run_backtest(StrategySpec.from_dict(_spec()), declared, _read_config(), initial_capital=1000)
    assert declared.index.tolist() == index.tolist()
    assert equity.attrs["assumptions_ledger"].entries["timestamps"] == "timestamps declared UTC by user"


@pytest.mark.parametrize("header", [False, True])
def test_convert_binance_klines(workspace, header):
    source = workspace / "klines.csv"
    output = workspace / "bars.csv"
    with source.open("w", newline="") as file:
        writer = csv.writer(file)
        if header:
            writer.writerow(["open_time", *range(11)])
        writer.writerow([1704067200123, 10, 11, 9, 10, 42, *range(6)])
    with pytest.raises(DataError, match="timestamp unit"):
        convert_klines(source, output, None)
    convert_klines(source, output, "ms")
    assert output.read_text().splitlines() == [
        "timestamp,open,high,low,close,volume",
        "2024-01-01T00:00:00.123000+00:00,10,11,9,10,42",
    ]


def test_pct_exit_distances_are_fractions():
    values = _spec()
    values["exit"]["sl"] = {"unit": "pct", "value": 5}
    with pytest.raises(UnsupportedError) as error:
        StrategySpec.from_dict(values)
    assert str(error.value) == "pct values are fractions of entry price (0.05 = 5%)"
    values["exit"]["sl"]["value"] = 0.05
    assert StrategySpec.from_dict(values).exit["sl"]["value"] == 0.05


def test_market_is_required():
    values = _spec()
    del values["market"]
    with pytest.raises(ValueError, match="market"):
        StrategySpec.from_dict(values)


def test_position_notional_is_limited_to_capital():
    spec = StrategySpec.from_dict(_spec(market="spot", sizing={"fixed_qty": 20}))
    index = pd.date_range("2024-01-01", periods=4, freq="h", tz="UTC")
    bars = _bars(index, 100, [1, 0, 0, 0])
    trades, _ = run_backtest(spec, bars, _read_config(), initial_capital=1000)
    assert trades.iloc[0]["qty"] == 10
