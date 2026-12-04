"""Read-only checks for the delivered three-strategy reference study."""
import json
import re
from html import unescape
from pathlib import Path

import numpy as np
import pandas as pd

import strategy_lab as lab


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-9)


def metrics(fills):
    net = fills.net
    r = net / fills.risk
    win, loss = net > 0, net < 0
    return dict(trades=len(net), win_rate=win.mean() if len(net) else None,
                net_usdt=net.sum(), expectancy_R=r.mean() if len(r) else None,
                profit_factor=net[win].sum() / -net[loss].sum() if loss.any() else None)


def compare(fills, saved):
    for key, value in metrics(fills).items():
        if value is None:
            assert saved[key] is None
        else:
            close(value, saved[key])


def check_replay(g, scale, prices, payments, execution):
    entry = pd.to_datetime(g.entry_time, utc=True)
    exit_time = pd.to_datetime(g.exit_time, utc=True)
    assert (entry.iloc[1:].array >= exit_time.iloc[:-1].array).all()
    capital = execution["capital_usdt"]
    equity = capital + g.net.cumsum()
    close(g.equity, equity)
    opening = equity.shift(fill_value=capital)
    close(g.qty, np.minimum(opening * execution["risk_fraction"] / g.risk_unit,
                            opening * execution["max_leverage"] / g.entry))
    close(g.entry, [prices[s].at[t] for s, t in zip(g.symbol, entry)])
    close(g.gross, g.qty * g.sign * (g.exit - g.entry))
    close(g.risk, g.qty * g.risk_unit)
    close(g.R, g.net / g.risk)
    turnover = g.qty * (g.entry + g.exit)
    close(g.fees, scale * turnover * execution["taker_fee_bps"] / 10000)
    slip = turnover * execution["market_slippage_bps"] / 10000
    for leg in ("entry", "exit"):
        impact = (g.qty * g[leg]) ** 2 * g[leg + "_band_bps"] / g[leg + "_depth"] / 10000
        slip += impact.fillna(0)
    close(g.slippage, scale * slip)
    carry = [payments[s].loc[(payments[s].index > a) & (payments[s].index <= b)].sum()
             for s, a, b in zip(g.symbol, entry, exit_time)]
    close(g.funding, g.qty * g.sign * carry)
    close(g.net, g.gross - g.fees - g.slippage - g.funding)


def verify():
    ref = Path("results/strategy_lab")
    saved = json.loads((ref / "study.json").read_text())
    sections = (ref / "report.html").read_text(encoding="utf-8").split("<section>")[1:]
    cfg = json.loads(Path("strategy_protocol.json").read_text())
    assert cfg == saved["protocol"]
    bounds = pd.to_datetime([cfg[k] for k in ("train_start", "validation_start", "test_start",
                                              "end_exclusive")], utc=True)
    fills = pd.read_csv(ref / "trades.csv", float_precision="round_trip")
    groups = fills.groupby(["strategy", "stage"], sort=False)
    print(f"{len(fills)} rows, {len(fills.columns)} fields, {len(groups)} replay groups")
    pools, funding = lab.prepare(cfg, bounds)
    prices, payments = {}, {}
    for symbol in cfg["symbols"]:
        bars = pd.read_parquet(lab.ROOT / f"{symbol}.parquet").sort_index()
        grid = pd.date_range(bounds[0] - pd.Timedelta(hours=12), bounds[-1],
                             freq="5min", inclusive="left")
        assert np.isfinite(bars.reindex(grid)[["open","high","low","close","volume"]]).all().all()
        prices[symbol] = bars.open
        rates = pd.read_parquet(lab.ROOT / f"{symbol}_funding.parquet").funding
        payments[symbol] = rates * bars.open.reindex(rates.index.floor("5min")).to_numpy()
    expected_groups = set()
    for (name, splits), section in zip(pools.items(), sections, strict=True):
        record = saved["strategies"][name]
        assert f"<h2>{name.replace('_', ' ').title()}</h2>" in section
        for orders, left, right in zip(splits, bounds[:-1], bounds[1:], strict=True):
            for order in orders:
                t = order["entry_time"]
                assert left <= t < order["exit_time"] <= t + cfg["max_hold_5m_bars"] * lab.STEP <= right
                assert order["entry"] == prices[order["symbol"]].at[t]
        train = pd.DataFrame(lab.portfolio(splits[0], funding))
        check_replay(train, 1, prices, payments, saved["execution"])
        compare(train, record["training"])
        close((train.gross / train.risk).mean(), record["training_gross_R"])
        close(((train.gross - train.net) / train.risk).mean(), record["training_cost_R"])
        rule, counts = record["rule"].split(". In training, ")
        skip = pd.Series(True, index=train.index)
        for condition in rule.removeprefix("Skip when ").split(" AND "):
            feature, op, threshold = condition.split()
            assert op in ("<=", ">")
            skip &= train[feature] <= float(threshold) if op == "<=" else train[feature] > float(threshold)
        r = train.net / train.risk
        assert counts == (f"{skip.sum()} fills averaged {r[skip].mean():+.3f}R versus "
                          f"{r[~skip].mean():+.3f}R on {(~skip).sum()} other fills.")
        assert record["rule"] in unescape(section)
        print(name, record["rule"])
        val = {}
        html_rows = re.findall(r"<tr>(<td>.*?)</tr>", section)
        for (stage, row), cells in zip(record["results"].items(), html_rows, strict=True):
            expected_groups.add((name, stage))
            g = groups.get_group((name, stage))
            check_replay(g, 2 if stage.endswith("double costs") else 1, prices, payments, saved["execution"])
            compare(g, row)
            m = metrics(g)
            strings = re.findall(r"<td>(.*?)</td>", cells)
            display = [stage, str(m["trades"]), f"{m['win_rate']:.1%}", f"{m['profit_factor']:.2f}",
                       f"{m['expectancy_R']:+.3f}", f"{m['net_usdt']:+,.2f}"]
            assert [strings[i] for i in (0, 1, 2, 3, 5, 6)] == display
            print(" | ".join(display))
            val[stage] = m
        base, trial = val["Validation baseline"], val["Validation critic"]
        gates = [trial["trades"] >= cfg["minimum_validation_fills"], trial["expectancy_R"] > 0,
                 trial["net_usdt"] > base["net_usdt"], trial["expectancy_R"] > base["expectancy_R"],
                 base["profit_factor"] is not None and trial["profit_factor"] > max(1, base["profit_factor"])]
        assert all(gates) == record["adopted"]
        assert not record["adopted"] and "Keep the baseline" in section
        a, b = [groups.get_group((name, s)).drop(columns="stage").reset_index(drop=True)
                for s in ("Test baseline", "Test selected")]
        pd.testing.assert_frame_equal(a, b, check_exact=True)
    assert set(groups.groups) == expected_groups


if __name__ == "__main__":
    verify()
