"""Build point-in-time candidate rows with 5m source bars and closed higher-timeframe context."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from ingest.collector import DATA,load_bars
from ingest.inspect_data import timeframes
from liqmap.reconstruct import LiquidationMap,LiqParams,PROFILES
from options_layer import summarize
from structure import Structure

P=json.loads(Path("protocol.json").read_text())

def zscore(series,window,min_periods):
    roll=series.rolling(window,min_periods=min_periods)
    return (series-roll.mean())/roll.std().replace(0,np.nan)

def atr(b):
    prev=b.close.shift()
    return pd.concat([b.high-b.low,(b.high-prev).abs(),(b.low-prev).abs()],axis=1).max(axis=1).rolling(14).mean()

def sources(symbol):
    options=[]
    for path in sorted((DATA/"options"/symbol).rglob("*.parquet")):
        chain=pd.read_parquet(path)
        options.append((pd.Timestamp(int(chain.available_at.max()),unit="ms",tz="UTC"),summarize(chain)))
    parts=list((DATA/"depth"/symbol).rglob("*.parquet"))
    depth=pd.concat([pd.read_parquet(p) for p in parts],ignore_index=True) if parts else pd.DataFrame()
    if len(depth):
        depth.index=pd.to_datetime(depth.ts,unit="ms",utc=True)
        depth=((depth.bid_usd-depth.ask_usd)/(depth.bid_usd+depth.ask_usd)).sort_index()
        depth=depth[~depth.index.duplicated(keep="last")]
    return sorted(options,key=lambda x:x[0]),depth

def build(symbol,minutes):
    b=load_bars(symbol)
    frame=timeframes(b,minutes)
    end=frame.index+pd.Timedelta(minutes=minutes)
    f=pd.DataFrame(index=frame.index)
    f["atr"]=atr(frame)
    f["imb"]=2*frame.taker_buy_base/frame.volume.replace(0,np.nan)-1
    f["cvd_div"]=f.imb.rolling(6).mean()-(frame.close-frame.close.shift(6))/(6*f.atr)
    for hours in (1,4):
        delta=frame.oi.pct_change(hours*60//minutes)
        f[f"oi_z{hours}"]=zscore(delta,"7D",24)
        ctx=timeframes(b,hours*60)
        trend=(ctx.close-ctx.close.shift(3))/atr(ctx)
        trend.index+=pd.Timedelta(hours=hours)
        f[f"trend{hours}"]=trend.reindex(end,method="ffill").to_numpy()
    f["high_vol"]=(f.atr/frame.close>(f.atr/frame.close).rolling("3D",min_periods=50).median()).astype(float)
    funding=pd.read_parquet(DATA/"funding"/f"{symbol}.parquet")
    funding.index=pd.to_datetime(funding.fundingTime,unit="ms",utc=True)
    f["funding_z"]=zscore(funding.funding,"30D",60).reindex(end,method="ffill").to_numpy()
    f["funding"]=funding.funding.reindex(end,method="ffill").to_numpy()
    basis=pd.read_parquet(DATA/"basis"/f"{symbol}.parquet")
    basis.index=pd.to_datetime(basis.ts,unit="ms",utc=True)+pd.Timedelta(minutes=5)
    f["basis_z"]=zscore(basis.basis,"7D",288).reindex(end,method="ffill",tolerance=pd.Timedelta(minutes=5)).to_numpy()
    options,depth=sources(symbol)
    f["book"]=depth.reindex(end,method="ffill",tolerance=pd.Timedelta(seconds=60)).to_numpy() if len(depth) else np.nan
    cfg=json.loads(Path(f"results/{symbol}_map.json").read_text())
    start=max(pd.Timestamp(cfg["day"],tz="UTC")+pd.Timedelta(days=1),b.index[0]+pd.Timedelta(days=3))
    params=LiqParams(weights=PROFILES[cfg["profile"]],beta=cfg["beta"],mmr=cfg["mmr"],w_fund=cfg["w_fund"])
    records=[]
    detector=Structure()
    exec_indices={ts:i for i,ts in enumerate(end)}
    opt_i=-1
    candles=list(frame.itertuples())
    fixed=f.to_dict("records")
    def collect(j,ledger):
        nonlocal opt_i
        ts=b.index[j]+pd.Timedelta(minutes=5)
        if ts not in exec_indices:
            return
        i=exec_indices[ts]
        bar=candles[i]
        row=fixed[i]
        a=row["atr"]
        levels=detector.update(bar.Index,bar.high,bar.low,a)
        if ts<start or not a>0:
            return
        while opt_i+1<len(options) and options[opt_i+1][0]<=ts:
            opt_i+=1
        opt=options[opt_i][1] if opt_i>=0 and ts-options[opt_i][0]<=pd.Timedelta(minutes=20) else {}
        px=bar.close
        clusters=ledger.clusters(px,px*0.0005)
        candidates=[("liq",r.price,r.side,r.mass_usd,0,0,0) for r in clusters.itertuples()]
        candidates += [("struct",l.price,l.kind,l.score(detector.i),l.touches,detector.i-l.born,l.stacked) for l in levels]
        candidates += [("opt",p,"wall",0,0,0,0) for p in opt.get("walls",[])]
        if not candidates:
            return
        common=dict(row,ts=ts,symbol=symbol,minutes=minutes,bar=i,close=px,oi=bar.oi,
                    opt_regime=opt.get("regime",np.nan),opt_flip=(opt.get("flip",np.nan)-px)/a)
        for k,w in enumerate((opt.get("walls",[])+[np.nan]*3)[:3]):
            common[f"opt_wall{k}"]=(w-px)/a
        for sign,name in [(1,"above"),(-1,"below")]:
            side=[c for c in candidates if c[0]=="liq" and sign*(c[1]-px)>0]
            nearest=min(side,key=lambda c:abs(c[1]-px),default=None)
            common["liq_"+name]=abs(nearest[1]-px)/a if nearest else np.nan
            common["liq_mass_"+name]=nearest[3]/(bar.oi*px) if nearest else np.nan
        for group,price,kind,value,touches,age,stack in candidates:
            distance=(price-px)/a
            if not 0<abs(distance)<=P["candidate_radius_atr"]:
                continue
            near={g for g,p,*_ in candidates if abs(price-p)<=P["confluence_radius_atr"]*a}
            opposite=[p for _,p,*_ in candidates if (p-px)*distance<0]
            records.append(dict(common,level=price,dist=distance,group=group,kind=kind,
                                struct_score=value if group=="struct" else np.nan,touches=touches,age=age,stack=stack,
                                liq_mass=value/(bar.oi*px) if group=="liq" else np.nan,confluence=len(near),
                                target=min(opposite,key=lambda p:abs(px-p),default=np.nan)))
    LiquidationMap(params).run(b,on_bar=collect)
    output=pd.DataFrame(records)
    out=DATA/"candidates"
    out.mkdir(exist_ok=True)
    output.to_parquet(out/f"{symbol}_{minutes}.parquet",index=False)
    print(symbol,minutes,len(output),"candidates",flush=True)
    return output

if __name__=="__main__":
    for symbol in P["symbols"]:
        for minutes in P["execution_minutes"]:
            build(symbol,minutes)
