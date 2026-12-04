"""Date-separated detector training, calibration, and liquidity-pool diagnostics."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from squeeze_monitor import FEATURES, SIDES, SYMBOLS, STEP, evidence
from liqmap.reconstruct import LiquidationMap
from features import atr

CFG=json.loads(Path("edge_protocol.json").read_text())
ROOT=Path("data/edge_history")
OUT=Path("results/backtest/edge")
PARTS={"fit":CFG["event_fit_days"],"cal":CFG["event_calibration_days"],"test":CFG["event_test_days"]}

def collect(bars):
    rows=[]; audit=[]
    for sym,b in bars.items():
        for side,sign in SIDES.items():
            f=evidence(b,side)
            for part,dates in PARTS.items():
                for date in dates:
                    day=pd.Timestamp(date,tz="UTC")
                    ticks=pd.read_parquet(ROOT/f"{sym}_events_{date}.parquet")
                    ticks=ticks[ticks.side.eq("buy" if sign==1 else "sell")]
                    amount=pd.Series((ticks.price*ticks.amount).to_numpy(),index=pd.to_datetime(ticks.timestamp,unit="us",utc=True))
                    grid=pd.date_range(day,periods=96,freq="15min")
                    volume=amount.resample("15min").sum().reindex(grid,fill_value=0) if len(amount) else pd.Series(0.,index=grid)
                    assert np.isclose(volume.sum(),amount.sum())
                    frame=f.reindex(grid).assign(amount=volume,symbol=sym,side=side,part=part,day=date)
                    audit.append(dict(symbol=sym,side=side,day=date,events=len(ticks),notional=float(volume.sum()),eligible=int(frame[FEATURES].notna().all(axis=1).sum())))
                    rows.append(frame.dropna())
    pd.DataFrame(audit).to_csv(OUT/"archive_audit.csv",index=False)
    return pd.concat(rows).sort_index()

def fit_detector(bars):
    d=collect(bars)
    fit=d[d.part=="fit"]
    cut=fit[fit.amount>0].groupby(["symbol","side"]).amount.quantile(.75)
    keys=pd.MultiIndex.from_frame(d[["symbol","side"]])
    d["burst"]=d.amount.to_numpy()>=cut.reindex(keys).to_numpy()
    f=d.part.eq("fit")
    prior=d[f].groupby(["symbol","side"]).burst.mean()
    model=make_pipeline(StandardScaler(),LogisticRegression(C=.25,max_iter=500)).fit(d.loc[f,FEATURES],d.loc[f,"burst"])
    d["raw"]=model.predict_proba(d[FEATURES])[:,1]
    d["prior"]=prior.reindex(keys).to_numpy()
    cal=d.part.eq("cal")
    alpha=min([0,.25,.5,.75,1],key=lambda w:brier_score_loss(d.burst[cal],w*d.raw[cal]+(1-w)*d.prior[cal]))
    d["prob"]=alpha*d.raw+(1-alpha)*d.prior
    thresholds=d[cal].groupby("symbol").volume_ratio.quantile(.8)
    d["active"]=(d.move_atr>=1)&(d.oi_change<0)&(d.taker_pressure>0)
    d["watch"]=(d.oi_build>0)&(d.funding_pressure>0)&(d.raw>d.prior)
    d["old_alert"]=d.watch|(d.active&(d.volume_ratio>=1.25))
    d["new_alert"]=d.watch|(d.active&(d.volume_ratio>=d.symbol.map(thresholds)))
    # Continuous priority used only for a retrospective equal-count diagnostic.
    d["priority"]=d.prob*(1+d.volume_ratio/d.symbol.map(thresholds))
    test=d[d.part=="test"].copy()
    test["equal_budget"]=False
    # Rows share timestamps; rank on a unique row index.
    test=test.reset_index(names="timestamp")
    test.loc[test.priority.nlargest(int(test.old_alert.sum())).index,"equal_budget"]=True
    test.to_csv(OUT/"event_test.csv",index=False)
    diagnostic=test.groupby(["symbol","side"]).apply(lambda t:pd.Series(dict(windows=len(t),bursts=t.burst.sum(),original_brier=brier_score_loss(t.burst,t.raw),adjusted_brier=brier_score_loss(t.burst,t.prob),base_brier=brier_score_loss(t.burst,t.prior))),include_groups=False)
    diagnostic.to_csv(OUT/"event_by_side.csv")
    metrics=[]
    for name in ["old_alert","new_alert","equal_budget"]:
        chosen=test[test[name]];hits=int(chosen.burst.sum())
        metrics.append(dict(rule=name,alerts=len(chosen),hits=hits,precision=hits/len(chosen) if len(chosen) else None,recall=hits/max(1,test.burst.sum()),false_alerts=len(chosen)-hits))
    result=dict(windows=len(test),bursts=int(test.burst.sum()),alpha=alpha,old_brier=brier_score_loss(test.burst,test.raw),
                calibrated_brier=brier_score_loss(test.burst,test.prob),base_brier=brier_score_loss(test.burst,test.prior),alerts=metrics)
    return model,prior,alpha,thresholds,result,d


def pool_audit(bars,events):
    rows=[]
    rng=np.random.default_rng(1729)
    for sym,b in bars.items():
        scale=atr(b)
        for part in ["cal","test"]:
            for date in PARTS[part]:
                day=pd.Timestamp(date,tz="UTC")
                sample=b.loc[day-pd.Timedelta(days=3):day+pd.Timedelta(days=1)-STEP]
                def capture(i,ledger):
                    ts=sample.index[i]+STEP
                    if ts<day or ts>=day+pd.Timedelta(days=1) or ts.minute%15 or i<863:
                        return
                    px=sample.close.iloc[i];a=scale.get(sample.index[i])
                    if not a>0:
                        return
                    for method,top,prominence in [("mass",6,.1),("near",30,.02)]:
                        clusters=ledger.clusters(px,px*.0005,top=top,prominence_frac=prominence)
                        for side,sign in SIDES.items():
                            pool=clusters[(clusters.side==side+"_liq")&((clusters.price-px)*sign>0)]
                            if not len(pool):
                                continue
                            p=pool.loc[pool.dist_pct.abs().idxmin(),"price"]
                            dist=abs(p-px)/a
                            control=px+sign*a*(np.floor(dist*2)/2+rng.uniform(0,.5))
                            for minutes in [15,120]:
                                future=b.loc[ts:ts+pd.Timedelta(minutes=minutes)-STEP]
                                if len(future)!=minutes//5 or future[["high","low"]].isna().any().any():
                                    continue
                                extreme=future.high.max() if sign==1 else future.low.min()
                                rows.append(dict(ts=ts,part=part,symbol=sym,side=side,method=method,horizon=minutes,
                                                 distance_atr=dist,hit=int(sign*(extreme-p)>=0),control=int(sign*(extreme-control)>=0)))
                # Skip gaps rather than inventing OI changes across missing bars.
                clean=sample.dropna()
                for _,block in clean.groupby(clean.index.to_series().diff().ne(STEP).cumsum()):
                    original=sample
                    sample=block
                    LiquidationMap().run(block,on_bar=capture)
                    sample=original
    results=pd.DataFrame(rows)
    labeled=events.reset_index(names="ts")[["ts","symbol","side","burst"]]
    results=results.merge(labeled,on=["ts","symbol","side"],how="left",validate="many_to_one")
    results.to_csv(OUT/"pools.csv",index=False)
    summary=results.groupby(["part","method","horizon"]).agg(n=("hit","size"),touch_rate=("hit","mean"),control_rate=("control","mean"),mean_distance_atr=("distance_atr","mean")).reset_index()
    dev=summary[summary.part=="cal"].copy()
    chosen=dev.assign(lift=dev.touch_rate-dev.control_rate).sort_values(["lift","horizon"],ascending=[False,True]).iloc[0]
    return dict(method=chosen.method,horizon=int(chosen.horizon),rows=summary.to_dict("records"))
