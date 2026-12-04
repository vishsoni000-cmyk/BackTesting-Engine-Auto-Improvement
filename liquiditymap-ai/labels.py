"""Future outcomes are isolated from feature construction and prediction."""
import numpy as np
import pandas as pd
from features import P
from ingest.collector import DATA, load_bars
from ingest.inspect_data import timeframes

def outcome(high,low,close,i,level,a,side,horizon,reverse_horizon):
    # side=+1 for an upper pool; express all moves in outward ATR units.
    finish=i+horizon+reverse_horizon
    if finish>=len(close):
        return None
    outside=high if side==1 else low
    inside=low if side==1 else high
    sweep=-1
    for j in range(i+1,i+horizon+1):
        if side*(outside[j]-level)>=P["penetration_atr"]*a:
            sweep=j
            break
    if sweep<0:
        return 0,np.nan,-1,-1,np.nan
    reclaim=-1
    wick=outside[sweep]
    for j in range(sweep,sweep+reverse_horizon+1):
        if reclaim<0:
            wick=max(wick,outside[j]) if side==1 else min(wick,outside[j])
        if side*(outside[j]-level)>=P["continuation_stop_atr"]*a:
            break
        if reclaim>=0 and -side*(inside[j]-level)>=P["reversal_target_atr"]*a:
            return 1,1,sweep,reclaim,wick
        if reclaim<0 and side*(close[j]-level)<0:
            reclaim=j
            # A close itself establishes a target hit even when the earlier path is unknown.
            if -side*(close[j]-level)>=P["reversal_target_atr"]*a:
                return 1,1,sweep,reclaim,wick
    return 1,0,sweep,reclaim,wick

def label(symbol,minutes):
    features=pd.read_parquet(DATA/"candidates"/f"{symbol}_{minutes}.parquet")
    bars=timeframes(load_bars(symbol),minutes)
    idx=bars.index+pd.Timedelta(minutes=minutes)
    high,low,close=(bars[c].to_numpy() for c in ["high","low","close"])
    n=P["sweep_horizon_minutes"]//minutes
    r=P["reversal_horizon_minutes"]//minutes
    rows=[]
    lookup={ts:i for i,ts in enumerate(idx)}
    duration=pd.Timedelta(minutes=(n+r)*minutes)
    for ts,level,a,d in features[["ts","level","atr","dist"]].itertuples(index=False,name=None):
        i=lookup.get(ts,-1)
        if i<0 or i+n+r>=len(idx) or idx[i+n+r]-ts!=duration:
            rows.append((np.nan,)*5)
        else:
            rows.append(outcome(high,low,close,i,level,a,1 if d>0 else -1,n,r))
    features[["sweep","reverse","sweep_bar","reclaim_bar","wick"]]=pd.DataFrame(rows,index=features.index)
    features["label_end"]=features.ts+pd.Timedelta(minutes=(n+r)*minutes)
    out=DATA/"labeled"
    out.mkdir(exist_ok=True)
    features.dropna(subset=["sweep"]).to_parquet(out/f"{symbol}_{minutes}.parquet",index=False)
    print(symbol,minutes,features.sweep.value_counts().to_dict(),flush=True)

if __name__=="__main__":
    for symbol in P["symbols"]:
        for minutes in P["execution_minutes"]:
            label(symbol,minutes)
