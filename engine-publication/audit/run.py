"""Run from the repository root after python audit/get_history.py."""
import json
import sys
from pathlib import Path
from statistics import mean, pstdev

import numpy as np
import pandas as pd

if __package__:
    from .get_history import DATA, MONTHS, SYMBOLS
else:
    from get_history import DATA, MONTHS, SYMBOLS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from autobacktest.engine import BacktestEngine
from autobacktest.journal import write_journal
from autobacktest.metrics import performance_metrics


class AuditStrategy:
    def __init__(self, name):
        self.name = name

    def generate_signals(self, data):
        close = data.close
        if self.name == "buy_hold":
            return pd.Series(1,index=close.index)
        if self.name == "mean_reversion":
            avg = close.rolling(20).mean()
            enter = close < avg - 2*close.rolling(20).std(ddof=0)
            leave = close >= avg
            return pd.Series(np.select([enter,leave],[1,0],default=np.nan)).ffill().fillna(0)
        day = data.timestamp.dt.floor("D")
        typical = (data.high+data.low+close)/3
        weights = data.volume.groupby(day).cumsum()
        vwap = (typical*data.volume).groupby(day).cumsum()/weights.replace(0,np.nan)
        above = close.gt(vwap)
        enter = above & ~above.shift(fill_value=False) & day.eq(day.shift()) & vwap.shift().notna()
        leave = ~above | day.ne(day.shift())
        return pd.Series(np.select([enter,leave],[1,0],default=np.nan)).ffill().fillna(0)


def reference_targets(data,name):
    position = 0
    window = []
    last_day = None
    above = False
    targets = []
    for row in data.itertuples():
        if name=="buy_hold":
            position=1
        elif name=="mean_reversion":
            window=(window+[row.close])[-20:]
            if len(window)==20:
                center=mean(window)
                if row.close<center-2*pstdev(window):
                    position=1
                elif row.close>=center:
                    position=0
        else:
            day=row.timestamp.date()
            if day!=last_day:
                value=volume=0.
                position=0
            prior_volume=volume
            volume+=row.volume
            value+=row.volume*(row.high+row.low+row.close)/3
            now=volume>0 and row.close>value/volume
            if not now:
                position=0
            elif day==last_day and prior_volume and not above:
                position=1
            above,last_day=now,day
        targets.append(position)
    return np.array(targets)


def reference_equity(data,target,fee,slip):
    held=np.r_[0,target[:-1]]
    previous=np.r_[0,held[:-1]]
    opening=data.open.to_numpy()
    close=data.close.to_numpy()
    # Compound overnight movement, execution friction, then intrabar movement.
    growth=np.where(previous,opening/np.r_[opening[0],close[:-1]],1.)
    growth*=np.where(held>previous,1/((1+slip)*(1+fee)),1.)
    growth*=np.where(held<previous,(1-slip)*(1-fee),1.)
    growth*=np.where(held,close/opening,1.)
    return np.cumprod(growth)*10000,held-previous


def history(sym, minutes=15):
    directory=DATA
    if not directory.is_dir():
        directory=ROOT.parent/"engine-audit"/"audit"/"data"
    parts=[pd.read_csv(directory/f"{sym}-{minutes}m-{m}.zip",header=None,usecols=range(6)) for m in MONTHS]
    bars=pd.concat(parts,ignore_index=True)
    bars.columns=["timestamp","open","high","low","close","volume"]
    bars.timestamp=pd.to_datetime(bars.timestamp,unit="us",utc=True)
    expected=pd.date_range("2025-05-01","2025-12-01",freq=f"{minutes}min",inclusive="left",tz="UTC")
    assert pd.DatetimeIndex(bars.timestamp).equals(expected)
    return bars


def run():
    output=ROOT/"audit"/"results"
    output.mkdir(exist_ok=True)
    rows=[]
    journals=[]
    for sym in SYMBOLS:
        data=history(sym)
        for name in ("mean_reversion","vwap_reclaim","buy_hold"):
            strategy=AuditStrategy(name)
            target=reference_targets(data,name)
            np.testing.assert_array_equal(strategy.generate_signals(data),target)
            for cut in (50,3557,len(data)-1):
                np.testing.assert_array_equal(strategy.generate_signals(data.iloc[:cut]),target[:cut])
            for cost in (0,1,2):
                fee,slip=.001*cost,.0005*cost
                result=BacktestEngine(fee_rate=fee,slippage_rate=slip).run(data,strategy)
                equity,changes=reference_equity(data,target,fee,slip)
                np.testing.assert_allclose(result.equity_curve.equity,equity,rtol=1e-10,atol=1e-8)
                ids=np.flatnonzero(changes)
                fills=result.trades
                np.testing.assert_array_equal(fills.timestamp.to_numpy(),data.timestamp.iloc[ids].to_numpy())
                np.testing.assert_array_equal(fills.side,np.where(changes[ids]>0,"buy","sell"))
                np.testing.assert_allclose(fills.price,data.open.iloc[ids]*(1+slip*changes[ids]))
                np.testing.assert_allclose(fills.fee,fills.quantity*fills.price*fee)
                metrics=performance_metrics(result.equity_curve,periods_per_year=365*96)
                returns=np.diff(equity)/equity[:-1]
                np.testing.assert_allclose(
                    [metrics["total_return_pct"],metrics["max_drawdown_pct"],metrics["annualized_volatility_pct"],metrics["sharpe_ratio"]],
                    [100*(equity[-1]/10000-1),100*min(equity/np.maximum.accumulate(equity)-1),
                     100*returns.std(ddof=1)*np.sqrt(365*96),returns.mean()/returns.std(ddof=1)*np.sqrt(365*96)],
                    atol=1e-8)
                buys=fills[fills.side=="buy"].reset_index(drop=True)
                sells=fills[fills.side=="sell"].reset_index(drop=True)
                opened=buys.iloc[:len(sells)]
                pnl=sells.notional-sells.fee-opened.notional-opened.fee
                nov=data.timestamp.searchsorted(pd.Timestamp("2025-11-01",tz="UTC"))
                rows.append(dict(symbol=sym,strategy=name,cost_multiple=cost,bars=len(data),
                    closed_trades=len(pnl),open_at_end=len(buys)>len(sells),
                    win_pct=100*(pnl>0).mean() if len(pnl) else None,
                    profit_factor=pnl.clip(lower=0).sum()/-pnl.clip(upper=0).sum() if (pnl<0).any() else None,
                    november_return_pct=100*(equity[-1]/equity[nov-1]-1),**metrics))
                if cost==1:
                    journals.append((sym,result))
                    fills.to_csv(output/f"{sym}_{name}_fills.csv",index=False)
    pd.DataFrame(rows).to_csv(output/"comparison.csv",index=False)
    write_journal(output/"journal.html", journals)
    print(pd.DataFrame(rows).query("cost_multiple == 1").to_string(index=False))


if __name__=="__main__":
    run()
