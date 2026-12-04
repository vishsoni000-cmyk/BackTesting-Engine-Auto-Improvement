"""Forecast forced-order bursts and monitor directional squeeze conditions."""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ingest.collector import DATA, load_bars, load_liquidations
from liqmap.reconstruct import LiquidationMap, LiqParams, PROFILES

OUT = Path("results/squeezes")
SYMBOLS = ("BTCUSDT","ETHUSDT")
SIDES = {"long": -1, "short": 1}
FEATURES = ["oi_change", "oi_build", "funding_pressure", "volume_ratio", "move_atr", "taker_pressure"]
STEP = pd.Timedelta(minutes=5)


def inputs(symbol):
    bars = load_bars(symbol).sort_index()
    # Keep missing candles visible to rolling calculations.
    bars = bars.asfreq("5min")
    funding = pd.read_parquet(DATA/"funding"/f"{symbol}.parquet")
    rates = funding.set_index(pd.to_datetime(funding.fundingTime,unit="ms",utc=True)).funding.sort_index()
    bars["funding"] = rates.reindex(bars.index+STEP-pd.Timedelta(milliseconds=1),method="ffill",
                                   tolerance=pd.Timedelta(hours=12)).to_numpy()
    return bars


def evidence(bars, side):
    sign = SIDES[side]
    prev = bars.close.shift()
    tr = pd.concat([bars.high-bars.low,(bars.high-prev).abs(),(bars.low-prev).abs()],axis=1).max(axis=1)
    atr = tr.shift().rolling(14).mean().replace(0,np.nan)
    d = pd.DataFrame(index=bars.index+STEP)
    values = {
        "oi_change": 100*(bars.oi/bars.oi.shift(3)-1),
        "oi_build": 100*(bars.oi.shift(3)/bars.oi.shift(15)-1),
        "funding_pressure": -sign*bars.funding*10000,
        "volume_ratio": bars.volume.rolling(3).sum()/(3*bars.volume.shift(3).rolling(48).median().replace(0,np.nan)),
        "move_atr": sign*(bars.close-bars.close.shift(3))/atr,
        "taker_pressure": sign*(2*bars.taker_buy_base.rolling(3).sum()/bars.volume.rolling(3).sum().replace(0,np.nan)-1),
    }
    for k,v in values.items():
        d[k]=v.to_numpy()
    valid=bars[["close","oi","volume"]].notna().all(axis=1).rolling(51).sum().eq(51)
    return d.where(valid.to_numpy()[:,None].repeat(len(FEATURES),axis=1)).replace([np.inf,-np.inf],np.nan)


def event_notional(events, side):
    sub = events[events.side.eq("SELL" if side=="long" else "BUY")]
    return pd.Series((sub.avg_price*sub.filled_qty).to_numpy(),
                     index=pd.to_datetime(sub.ts,unit="ms",utc=True)).sort_index()


def train(day):
    start=pd.Timestamp(day,tz="UTC")
    split=start+pd.Timedelta(hours=12)
    slots=pd.date_range(start,periods=96,freq="15min")
    parts=[]; thresholds={}; priors={}
    for symbol in SYMBOLS:
        bars=inputs(symbol)
        events=pd.read_parquet(DATA/"archive"/symbol/f"{day}.parquet")
        for side in SIDES:
            d=evidence(bars,side).reindex(slots)
            if d.isna().any().any():
                raise ValueError(f"Incomplete historical inputs for {symbol} on {day}")
            totals=event_notional(events,side).resample("15min").sum().reindex(slots,fill_value=0.)
            early=totals.loc[totals.index<split]
            threshold=early[early>0].quantile(.75)
            if not np.isfinite(threshold):
                raise ValueError("No training liquidations for "+symbol+" "+side)
            key=symbol+" "+side
            thresholds[key]=float(threshold)
            d["burst"]=totals.ge(threshold).astype(int)
            priors[key]=float(d.loc[d.index<split,"burst"].mean())
            parts.append(d.assign(symbol=symbol,side=side,observed_usdt=totals,baseline=priors[key]))
    df=pd.concat(parts).sort_index()
    fit=df[df.index<split]
    test=df[df.index>=split].copy()
    model=make_pipeline(StandardScaler(),LogisticRegression(C=.25,max_iter=500))
    model.fit(fit[FEATURES],fit.burst)
    test["forecast"]=model.predict_proba(test[FEATURES])[:,1]
    metrics=[]
    for key,t in [("combined",test),*list(test.groupby(["symbol","side"]))]:
        metrics.append(dict(group=str(key),windows=len(t),bursts=int(t.burst.sum()),
                            brier=brier_score_loss(t.burst,t.forecast),baseline_brier=brier_score_loss(t.burst,t.baseline),
                            auc=roc_auc_score(t.burst,t.forecast) if t.burst.nunique()>1 else None))
    OUT.mkdir(exist_ok=True,parents=True)
    test.rename_axis("as_of").to_csv(OUT/"holdout.csv")
    pd.DataFrame(metrics).to_csv(OUT/"validation.csv",index=False)
    joblib.dump(dict(model=model,thresholds=thresholds,priors=priors,day=day),OUT/"detector.joblib")
    print(pd.DataFrame(metrics).to_string(index=False))


def stage(x, score, prior, observed):
    if x.move_atr>=1 and x.volume_ratio>=1.25 and x.oi_change<0 and x.taker_pressure>0:
        return "Squeeze in progress (forced orders observed)" if observed>0 else "Possible squeeze in progress"
    if x.oi_build>0 and x.funding_pressure>0 and score>prior:
        return "Developing squeeze watch"
    return "No directional setup"


def scan(bundle,symbol,now):
    bars=inputs(symbol)
    ts=bars.index[-1]+STEP
    px=float(bars.close.iloc[-1])
    cfg=json.loads(Path(f"results/{symbol}_map.json").read_text())
    params=LiqParams(weights=PROFILES[cfg["profile"]],beta=cfg["beta"],mmr=cfg["mmr"],w_fund=cfg["w_fund"])
    ledger=LiquidationMap(params)
    # Reset the ledger at a data gap; it needs three uninterrupted days to warm up.
    intact=bars.dropna(subset=["oi","close","funding"])
    gaps=intact.index.to_series().diff().gt(STEP)
    if gaps.any():
        intact=intact.loc[gaps[gaps].index[-1]:]
    pools=pd.DataFrame()
    if len(intact)>=864 and intact.index[-1]==bars.index[-1]:
        ledger.run(intact)
        pools=ledger.clusters(px,px*.0005)
    events=load_liquidations(symbol)
    rows=[]
    for side,sign in SIDES.items():
        d=evidence(bars,side).iloc[[-1]]
        key=symbol+" "+side
        usd=event_notional(events,side)
        obs=float(usd[(usd.index>=ts-pd.Timedelta(minutes=15))&(usd.index<ts)].sum())
        nearest=None
        if len(pools):
            candidates=pools[(pools.side==side+"_liq")&((pools.price-px)*sign>0)]
            if len(candidates):
                nearest=float(candidates.loc[candidates.dist_pct.abs().idxmin(),"price"])
        x=d.iloc[0]
        valid=bool(d.notna().all().all())
        p=float(bundle["model"].predict_proba(d)[0,1]) if valid else None
        fresh=pd.Timedelta(0)<=now-ts<=pd.Timedelta(minutes=10)
        state=stage(x,p,bundle["priors"][key],obs) if valid and fresh else ("Stale data" if not fresh else "Missing inputs")
        rows.append(dict(symbol=symbol,as_of=ts.isoformat(),exposed_side=side,direction="down" if sign<0 else "up",
                         status=state,close=px,estimated_pool=nearest,burst_probability=p if fresh else None,
                         burst_threshold_usdt=bundle["thresholds"][key],historical_base_rate=bundle["priors"][key],
                         recent_recorded_liquidations_usdt=obs,**{k:float(v) if pd.notna(v) else None for k,v in x.items()},
                         funding_bps=float(bars.funding.iloc[-1]*10000) if pd.notna(bars.funding.iloc[-1]) else None))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",metavar="UTC-DAY")
    parser.add_argument("--watch",action="store_true")
    args=parser.parse_args()
    if args.train or not (OUT/"detector.joblib").exists():
        train(args.train or "2026-11-01")
    bundle=joblib.load(OUT/"detector.joblib")
    while True:
        now=pd.Timestamp.now(tz="UTC")
        rows=[r for sym in SYMBOLS for r in scan(bundle,sym,now)]
        tmp=OUT/"latest.tmp"
        tmp.write_text(json.dumps(dict(checked_at=now.isoformat(),training_day=bundle["day"],horizon_minutes=15,signals=rows),
                                  indent=2,allow_nan=False))
        tmp.replace(OUT/"latest.json")
        d=pd.DataFrame(rows)
        d["15m burst"]=d.burst_probability.map(lambda p:f"{p:.1%}" if pd.notna(p) else "unavailable")
        d["cutoff USDT"]=d.burst_threshold_usdt.round()
        print(d[["as_of","symbol","exposed_side","status","close","estimated_pool","15m burst","cutoff USDT",
                 "oi_change","funding_bps","volume_ratio","move_atr"]].round(3).to_string(index=False),flush=True)
        if not args.watch:
            break
        time.sleep(60)

if __name__=="__main__":
    main()
