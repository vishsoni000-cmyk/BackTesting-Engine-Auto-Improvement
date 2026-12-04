"""
Independent reference backtester for parity-testing autobacktest.
Usage:  python ref_backtest.py btc_1h.csv

Rules (identical for every variant, so you can mirror them in your engine):
  * Signal is computed on the CLOSE of bar i, using only data up to and including bar i.
    Channel levels use the PRIOR N bars (shift(1)), so the current bar is never in its own channel.
  * Fill happens at the OPEN of bar i+1. No slippage.
  * Fee = FEE per side, charged on notional at entry and again at exit.
  * 100% of equity per trade, no leverage, compounding. No stops. No funding.
  * Open position at the last bar is closed at the last close.
  * Equity is marked to market at every bar close.
"""
import sys
import numpy as np
import pandas as pd

FEE = 0.0005            # 0.05% per side (Binance USDT-M taker, base tier)
BARS_PER_YEAR = 24 * 365


def load(path):
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    tcol = next(c for c in df.columns
                if c in ("open_time", "open time", "timestamp", "time", "datetime", "date"))
    t = df[tcol]
    if np.issubdtype(t.dtype, np.number):
        unit = "ms" if t.iloc[0] > 1e11 else "s"
        ts = pd.to_datetime(t, unit=unit, utc=True)
    else:
        ts = pd.to_datetime(t, utc=True)
    out = df[["open", "high", "low", "close"]].astype(float).copy()
    out.index = ts
    out = out[~out.index.duplicated(keep="first")].sort_index()
    return out


def run(df, entry_n, exit_n, allow_short):
    o, h, l, c = (df[x].to_numpy() for x in ("open", "high", "low", "close"))
    n = len(df)
    up_entry = df["high"].rolling(entry_n).max().shift(1).to_numpy()
    dn_entry = df["low"].rolling(entry_n).min().shift(1).to_numpy()
    dn_exit = df["low"].rolling(exit_n).min().shift(1).to_numpy()
    up_exit = df["high"].rolling(exit_n).max().shift(1).to_numpy()

    eq = 1.0                 # equity (base, after entry fee when in a position)
    pos = 0                  # +1 long, -1 short, 0 flat
    entry_px = np.nan
    entry_i = -1
    pending = None           # order decided at previous close, filled at this open
    curve = np.empty(n)
    trades = []

    def close_trade(i, px):
        nonlocal eq, pos
        gross = eq * (1 + pos * (px / entry_px - 1))
        net = gross * (1 - FEE)
        trades.append(dict(side="long" if pos == 1 else "short",
                           entry_time=df.index[entry_i], entry_px=entry_px,
                           exit_time=df.index[i], exit_px=px,
                           ret_pct=(net / eq_before_entry - 1) * 100))
        eq = net
        pos = 0

    eq_before_entry = 1.0
    for i in range(n):
        if pending is not None:
            if pos != 0:
                close_trade(i, o[i])
            if pending != 0:
                eq_before_entry = eq
                eq = eq * (1 - FEE)
                pos, entry_px, entry_i = pending, o[i], i
            pending = None

        curve[i] = eq * (1 + pos * (c[i] / entry_px - 1)) if pos != 0 else eq

        want = pos
        if pos == 0:
            if c[i] > up_entry[i]:
                want = 1
            elif allow_short and c[i] < dn_entry[i]:
                want = -1
        elif pos == 1 and c[i] < dn_exit[i]:
            want = 0
        elif pos == -1 and c[i] > up_exit[i]:
            want = 0
        if want != pos:
            pending = want

    if pos != 0:
        close_trade(n - 1, c[-1])
        curve[-1] = eq
    return pd.Series(curve, index=df.index), pd.DataFrame(trades)


def metrics(curve, trades):
    r = curve.pct_change().fillna(0)
    yrs = (curve.index[-1] - curve.index[0]).total_seconds() / (365.25 * 86400)
    tot = curve.iloc[-1] - 1
    dd = (curve / curve.cummax() - 1).min()
    sharpe = r.mean() / r.std() * np.sqrt(BARS_PER_YEAR) if r.std() > 0 else np.nan
    out = dict(total_return_pct=tot * 100,
               cagr_pct=((curve.iloc[-1]) ** (1 / yrs) - 1) * 100,
               max_dd_pct=dd * 100,
               sharpe_hourly_ann=sharpe,
               trades=len(trades))
    if len(trades):
        w = trades[trades.ret_pct > 0].ret_pct
        lo = trades[trades.ret_pct <= 0].ret_pct
        out.update(win_rate_pct=len(w) / len(trades) * 100,
                   profit_factor=(w.sum() / -lo.sum()) if lo.sum() < 0 else np.inf,
                   avg_trade_pct=trades.ret_pct.mean())
    return out


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "btc_1h.csv"
    df = load(path)
    print(f"Bars: {len(df)}  {df.index[0]} -> {df.index[-1]}")
    bh = df["close"].iloc[-1] / df["open"].iloc[0] - 1
    print(f"Buy&hold (first open -> last close, no fees): {bh*100:.2f}%\n")

    variants = {
        "A_don480_240_long":  (480, 240, False),   # 20d breakout, 10d exit
        "B_don480_240_ls":    (480, 240, True),
        "C_don240_120_long":  (240, 120, False),   # 10d breakout, 5d exit
    }
    for name, (en, ex, sh) in variants.items():
        curve, trades = run(df, en, ex, sh)
        trades.to_csv(f"ref_trades_{name}.csv", index=False)
        curve.to_csv(f"ref_equity_{name}.csv", header=["equity"])
        m = metrics(curve, trades)
        print(name)
        for k, v in m.items():
            print(f"  {k:18s} {v:,.3f}")
        print()
