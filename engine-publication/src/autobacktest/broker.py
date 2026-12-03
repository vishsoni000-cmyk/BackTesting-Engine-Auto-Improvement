"""Reconstruct flat-to-flat broker trades from signed executions, in exchange time."""
from datetime import time
import numpy as np
import pandas as pd

HEADERS="sym exside ordst perpl grosspl time exdate cy gwfee actfee execfee clrfee regfee px share mkt netpnl".split()
FEES="gwfee actfee execfee clrfee regfee".split()


def clock(value):
    if isinstance(value,time):
        return value.isoformat()
    if isinstance(value,(int,float)) and 0<=value<1:
        return str(pd.Timedelta(seconds=round(value*86400))).split()[-1]
    return str(value).strip()


def broker_review(frame,zone="America/New_York"):
    f=frame.dropna(how="all").copy()
    f=f[f.ordst.astype(str).str.strip().str.lower().eq("filled")].copy()
    if f.empty:
        raise ValueError("No Filled rows.")
    if f[["sym","cy","exside","time","exdate"]].isna().any().any():
        raise ValueError("Missing asset, currency, side or execution time.")
    dates=f.exdate.astype(str).str.replace(r"\.0$","",regex=True)
    dates=pd.to_datetime(dates,format="mixed").dt.strftime("%Y-%m-%d")
    f["timestamp"]=pd.to_datetime(dates+" "+f.time.map(clock),format="mixed").dt.tz_localize(zone,ambiguous="raise",nonexistent="raise")
    for k in ["px","share","grosspl","netpnl",*FEES]:
        f[k]=pd.to_numeric(f[k],errors="raise")
        if not np.isfinite(f[k]).all():
            raise ValueError(f"Missing or invalid {k}.")
    if (f[["px","share"]]<=0).any().any():
        raise ValueError("Share and Px must be positive.")
    f["fee"]=f[FEES].sum(axis=1)
    f=f.sort_values("timestamp",kind="stable")
    finished=[]
    positions=[]
    for (asset,currency),group in f.groupby(["sym","cy"]):
        pos=0.
        for row in group.itertuples():
            action=row.exside.strip().lower().replace(" ","")
            if action not in ("buy","buytocover","cover","shortsell","sellshort","sell"):
                raise ValueError(f"Unknown ExSide {row.exside}.")
            sign=1 if action in ("buy","buytocover","cover") else -1
            if (action=="sell" and pos<=0 or action in ("cover","buytocover") and pos>=0
                    or action in ("shortsell","sellshort") and pos>0):
                raise ValueError(f"{asset} has an unmatched {row.exside} at {row.timestamp}. Include its opening fills.")
            if pos==0:
                entry_time=row.timestamp
                direction=sign
                opened=closed=entry_value=exit_value=fees=broker_net=broker_gross=0.
                count=0
            if direction==sign:
                opened+=row.share
                entry_value+=row.share*row.px
            else:
                if row.share>abs(pos)+1e-9:
                    raise ValueError(f"{asset} crosses through zero in one fill. Split the reversal into closing and opening fills.")
                closed+=row.share
                exit_value+=row.share*row.px
            count+=1
            fees+=row.fee
            broker_net+=row.netpnl
            broker_gross+=row.grosspl
            pos+=sign*row.share
            if abs(pos)<1e-9:
                pos=0.
                gross=direction*(exit_value-entry_value)
                finished.append(dict(asset=asset,currency=currency,direction="Long" if direction==1 else "Short",
                    entry=entry_time,exit=row.timestamp,entry_price=entry_value/opened,exit_price=exit_value/closed,
                    shares=closed,fills=count,hold_seconds=(row.timestamp-entry_time).total_seconds(),
                    gross=gross,fees=fees,net=gross-fees,broker_gross=broker_gross,broker_net=broker_net,
                    difference=gross-fees-broker_net))
        if pos:
            positions.append(dict(asset=asset,currency=currency,entry=entry_time,signed_shares=pos))
    return f,pd.DataFrame(finished),pd.DataFrame(positions)
