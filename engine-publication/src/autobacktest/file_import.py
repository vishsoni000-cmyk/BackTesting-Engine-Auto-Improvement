"""Replay exported candle targets or account for recorded spot fills."""
from dataclasses import replace
from io import BytesIO
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .engine import BacktestEngine, BacktestResult
from .journal import analyze, check_sample
from .ohlcv import validate_ohlcv


def read_table(name, content, sheet=0):
    source=BytesIO(content)
    if Path(name).suffix.lower()==".csv":
        frame=pd.read_csv(source,sep=None,engine="python",encoding="utf-8-sig")
    else:
        frame=pd.read_excel(source,sheet_name=sheet)
    frame.columns=[re.sub(r"[\s-]+","_",str(k).strip().lower()) for k in frame]
    if frame.columns.duplicated().any():
        raise ValueError("Column names must be unique.")
    return frame


def timestamps(values):
    if values.isna().any():
        raise ValueError("Missing timestamp.")
    if pd.api.types.is_numeric_dtype(values):
        magnitude=values.abs().median()
        if magnitude<1e8:
            raise ValueError("Use an Excel date cell, ISO timestamp or Unix epoch.")
        unit="ns" if magnitude>=1e17 else "us" if magnitude>=1e14 else "ms" if magnitude>=1e11 else "s"
        return pd.to_datetime(values,unit=unit,utc=True)
    return pd.to_datetime(values,utc=True,format="mixed")


def normalize(frame):
    frame=frame.copy()
    frame["timestamp"]=timestamps(frame.timestamp)
    if "symbol" in frame and frame.symbol.nunique(dropna=False)>1:
        raise ValueError("Select one symbol per run.")
    return frame.sort_values("timestamp",kind="stable").reset_index(drop=True)


class UploadedTargets:
    def __init__(self,name,frame):
        self.name=name
        self.frame=frame.set_index("timestamp")

    def generate_signals(self,bars):
        return pd.Series(self.frame.signal.reindex(bars.timestamp).to_numpy(),index=bars.index)

    def entry_plan(self,previous,price):
        return self.frame.loc[previous.name].filter(["stop","target","tag"]).dropna().to_dict()


def replay_signals(frame,name,capital,fee_bps,slippage_bps, *, execution=None):
    frame=normalize(frame)
    if "signal" not in frame:
        raise ValueError("Supply a 0 or 1 target position on every candle.")
    for col in ("stop","target"):
        if col in frame:
            frame[col]=pd.to_numeric(frame[col],errors="raise")
            if not np.isfinite(frame[col].dropna()).all():
                raise ValueError(f"Invalid {col} value.")
    engine=BacktestEngine(capital,fee_bps/10000,slippage_bps/10000,execution=execution)
    return engine.run(frame,UploadedTargets(name,frame))


def replay_fills(frame,market,name,capital):
    fills=normalize(frame)
    market=normalize(market)
    if "symbol" in fills and "symbol" in market and set(fills.symbol)!=set(market.symbol):
        raise ValueError("Fill and candle symbols differ.")
    bars=validate_ohlcv(market)
    check_sample(bars.timestamp)
    if not np.isfinite(capital) or capital<=0:
        raise ValueError("Starting cash must be positive.")
    for k in ("price","quantity","fee"):
        fills[k]=pd.to_numeric(fills[k],errors="raise")
        if not np.isfinite(fills[k]).all() or (fills[k]<0).any() or (k!="fee" and fills[k].eq(0).any()):
            raise ValueError(f"Invalid fill {k}.")
    fills["side"]=fills.side.astype(str).str.lower().str.strip()
    expected=["buy" if i%2==0 else "sell" for i in range(len(fills))]
    if fills.side.tolist()!=expected or fills.timestamp.duplicated().any():
        raise ValueError("Use alternating whole-position spot buys and sells, one fill per bar open.")
    if not fills.timestamp.isin(bars.timestamp).all():
        raise ValueError("Each fill must match a candle opening timestamp within the supplied history.")
    buys=fills.quantity.iloc[::2].to_numpy()
    sells=fills.quantity.iloc[1::2].to_numpy()
    if not np.allclose(buys[:len(sells)],sells,rtol=1e-12,atol=0):
        raise ValueError("Sell quantities must close their corresponding purchases.")
    fills["notional"]=fills.price*fills.quantity
    trades=fills.set_index("timestamp")
    signs=trades.side.map({"buy":1,"sell":-1})
    curve=bars.set_index("timestamp")[["close"]].copy()
    balance=float(capital)
    balances=[]
    for fill in trades.itertuples():
        if fill.side=="buy":
            balance-=fill.notional+fill.fee
            if abs(balance)<=4*np.spacing(fill.notional+fill.fee):
                balance=0.
        else:
            balance+=fill.notional-fill.fee
        balances.append(balance)
    curve["cash"]=pd.Series(balances,index=trades.index,dtype=float).reindex(curve.index).ffill().fillna(capital)
    if (curve.cash < -1e-7).any():
        raise ValueError("The imported fills exceed starting cash. Check the initial balance and fees.")
    curve["quantity"]=trades.quantity.where(signs.eq(1),0).reindex(curve.index).ffill().fillna(0)
    curve["position"]=curve.quantity.gt(0).astype(int)
    curve["equity"]=curve.cash+curve.quantity*curve.close
    equity=curve.equity.iloc[-1]
    result=BacktestResult(curve.reset_index(),fills,capital,curve.cash.iloc[-1],equity,100*(equity/capital-1))
    strategy=type("RecordedFills",(),{"name":name+" (recorded fills)"})()
    return replace(result,journal=dict(analyze(bars,result,strategy), execution={'model': 'recorded'}))
