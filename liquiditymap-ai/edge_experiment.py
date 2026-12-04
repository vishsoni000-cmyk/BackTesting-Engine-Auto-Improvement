"""Locked chronological risk/reward experiment. Results stay separate from live signals."""
import json
import numpy as np
import pandas as pd
from scipy.stats import norm
from backtest import portfolio
from edge_events import CFG,OUT,ROOT,fit_detector,pool_audit
from features import atr
from squeeze_monitor import FEATURES,SIDES,SYMBOLS,STEP,evidence


def bracket(path,sign,risk,has_target=True):
    entry=path[0,0];stop=entry-sign*risk;target=entry+sign*CFG["price_target_r"]*risk
    for j,(op,hi,lo,cl) in enumerate(path):
        bad=lo if sign==1 else hi
        good=hi if sign==1 else lo
        if sign*(bad-stop)<=0:
            return j,min(op,stop) if sign==1 else max(op,stop),"stop"
        if has_target and sign*(good-target)>=0:
            return j,target,"target"
    return len(path)-1,cl,"time"


def before(book,t,sign):
    # Strictly earlier snapshot, available for up to 2 minutes.
    i=book.index.searchsorted(t)-1
    if i<0 or t-book.index[i]>pd.Timedelta(minutes=2):
        return None,0.
    row=book.iloc[i]
    val=row.ask_depth if sign==1 else row.bid_depth
    return (val,row.band_bps) if np.isfinite(val) and val>0 else (None,0.)


def opportunities(b,sym,detector,prior,blend,volume_threshold,excursion):
    book=pd.read_parquet(ROOT/f"{sym}_depth.parquet")
    tape=b[["open","high","low","close"]].to_numpy()
    a=atr(b).shift()
    prev_high=b.high.shift(2).rolling(20).max()
    prev_low=b.low.shift(2).rolling(20).min()
    average=b.close.shift().rolling(48).mean()
    rows=[]
    for side,sign in SIDES.items():
        ds=evidence(b,side).dropna()
        ds=ds[(ds.index>=pd.Timestamp(CFG["trade_development"][0],tz="UTC")-STEP)&(ds.index<pd.Timestamp(CFG["trade_test"][1],tz="UTC"))]
        raw=detector.predict_proba(ds[FEATURES])[:,1]
        ref=prior[sym,side]
        raw_active=(ds.move_atr>=1)&(ds.oi_change<0)&(ds.volume_ratio>=1.25)&(ds.taker_pressure>0)
        watch=(ds.oi_build>0)&(ds.funding_pressure>0)&(raw>ref)
        original=(raw_active|watch)
        qualified=watch|((ds.move_atr>=1)&(ds.oi_change<0)&(ds.taker_pressure>0)&(ds.volume_ratio>=volume_threshold[sym]))
        first=qualified & (~qualified.shift(fill_value=False)|ds.index.to_series().diff().ne(STEP))
        # Failed squeeze: following an active alert, close back through the alert candle midpoint.
        prior_active=raw_active.shift(fill_value=False)&ds.index.to_series().diff().eq(STEP)
        for j,i in enumerate(b.index.get_indexer(ds.index)):
            if i<2 or not (original.iloc[j] or first.iloc[j] or prior_active.iloc[j]):
                continue
            ts=b.index[i];entry=tape[i,0]; vol=a.iloc[i]
            cl=tape[i-1,3]
            boundary=prev_high.iloc[i] if sign==1 else prev_low.iloc[i]
            breakout=sign*(cl-boundary)>0 and sign*(cl-average.iloc[i])>0
            failed=prior_active.iloc[j] and sign*(cl-(tape[i-2,1]+tape[i-2,2])/2)<0
            mode="active" if raw_active.iloc[j] else "watch"
            candidates=[(0,sign),(1,sign)] if original.iloc[j] else []
            if first.iloc[j]:
                candidates.extend([(2,sign),(3,sign)])
                if breakout:
                    candidates.append((4,sign))
            if failed:
                candidates.append((5,-sign))
            for variant,direction in candidates:
                risk=vol*(1 if variant==0 else CFG["stop_atr"])
                if not risk>0:
                    continue
                depth,band=before(book,ts,direction)
                estimated_bps=13+(2*band*20000/depth if depth else 0)
                if variant>=3 and (depth is None or estimated_bps*entry/10000/risk>CFG["roundtrip_cost_max_r"] or
                                  excursion[sym,mode]<=estimated_bps):
                    continue
                hold=3 if variant==0 else CFG["max_hold_bars"]
                path=tape[i:i+hold]
                boundary_time=CFG["trade_development"][1] if ts<pd.Timestamp(CFG["trade_test"][0],tz="UTC") else CFG["trade_test"][1]
                if len(path)<hold or not np.isfinite(path).all() or ts+hold*STEP>pd.Timestamp(boundary_time,tz="UTC"):
                    continue
                e,px,why=bracket(path,direction,risk,variant!=0)
                exit_time=ts+(e+1)*STEP
                out_depth,out_band=before(book,ts+e*STEP,-direction)
                rows.append(dict(strategy=CFG["variants"][variant],symbol=sym,signal=ts,entry_time=ts,
                                 exit_time=exit_time,score=blend*raw[j]+(1-blend)*ref,minutes=5,sign=direction,setup="squeeze",
                                 entry=entry,exit=px,stop=entry-direction*risk,target=entry+direction*2*risk if variant else None,
                                 risk_unit=risk,reason=why,entry_depth=depth,entry_band_bps=band,exit_depth=out_depth,
                                 exit_band_bps=out_band,spread_observed=False,raw_probability=raw[j],state=mode,
                                 mfe_unit=0.,mae_unit=0.))
    return rows


def summary(trades):
    net=np.array([t["net"] for t in trades]);r=np.array([t["R"] for t in trades])
    wins=net>0;loss=net<0
    def payoff(x):
        return float(x[wins].mean()/-x[loss].mean()) if wins.any() and loss.any() else None
    path=np.r_[0,net.cumsum()]
    return dict(trades=len(net),wins=int(wins.sum()),win_rate=float(wins.mean()) if len(net) else None,
                profit_factor=float(net[wins].sum()/-net[loss].sum()) if loss.any() else None,
                realized_payoff=payoff(net),realized_payoff_R=payoff(r),expectancy_R=float(r.mean()) if len(r) else None,
                net_usdt=float(net.sum()),max_dd=float((path-np.maximum.accumulate(path)).min()),
                target_hits=sum(t["reason"]=="target" for t in trades),time_exits=sum(t["reason"]=="time" for t in trades))


def experiment():
    OUT.mkdir(parents=True,exist_ok=True)
    bars={s:pd.read_parquet(ROOT/f"{s}.parquet").asfreq("5min") for s in SYMBOLS}
    model,priors,blend,thresholds,event_result,events=fit_detector(bars)
    pool_result=pool_audit(bars,events)
    funding={};proposals=[]
    for sym,b in bars.items():
        f=pd.read_parquet(ROOT/f"{sym}_funding.parquet")
        f["payment"]=f.funding*b.open.reindex(f.index,method="ffill",tolerance=STEP)
        funding[sym]=f
        # Pre-development conditional favorable excursion from calibration days only.
        history=events[(events.symbol==sym)&(events.part=="cal")].copy()
        mfe={"active":[],"watch":[]}
        for ts,x in history.iterrows():
            if not x.old_alert:
                continue
            p=b.loc[ts:ts+47*STEP]
            if len(p)!=48 or p.index[-1]+STEP>pd.Timestamp(CFG["trade_development"][0],tz="UTC") or p[["high","low"]].isna().any().any():
                continue
            sign=SIDES[x.side]; entry=p.open.iloc[0]
            best=p.high.max() if sign==1 else p.low.min()
            mfe["active" if x.active and x.volume_ratio>=1.25 else "watch"].append(sign*(best/entry-1)*10000)
        excursion={(sym,k):float(np.median(v)) if v else 0 for k,v in mfe.items()}
        proposals.extend(opportunities(b,sym,model,priors,blend,thresholds,excursion))
    all_stats=[];journal=[];selected=None
    for part,dates in [("development",CFG["trade_development"]),("test",CFG["trade_test"])]:
        lo,hi=(pd.Timestamp(s,tz="UTC") for s in dates)
        for variant in CFG["variants"]:
            orders=[o for o in proposals if o["strategy"]==variant and lo<=o["signal"]<hi]
            for cost in [1,2]:
                t=portfolio(orders,funding,cost)
                assert all(x["exit_time"]<=y["entry_time"] for x,y in zip(t,t[1:]))
                assert all(np.isfinite(x["net"]) for x in t)
                all_stats.append(dict(period=part,strategy=variant,cost=cost,**summary(t)))
                journal.extend(dict(x,period=part,cost=cost) for x in t)
        if part=="development":
            eligible=[x for x in all_stats if x["cost"]==1 and x["strategy"] in CFG["variants"][2:]
                      and x["trades"]>=CFG["minimum_development_trades"]]
            selected=sorted(eligible,key=lambda x:(-x["expectancy_R"],x["strategy"]))[0]["strategy"] if eligible else None
    primary=next((x for x in all_stats if x["strategy"]==selected and x["period"]=="test" and x["cost"]==1),None)
    interval=None
    if primary and primary["trades"]:
        t=pd.DataFrame([x for x in journal if x["strategy"]==selected and x["period"]=="test" and x["cost"]==1])
        by_day=t.assign(day=t.exit_time.dt.floor("D"),won=t.net>0).groupby("day").agg(pnl=("net","sum"),wins=("won","sum"),n=("net","size"))
        days=pd.date_range(CFG["trade_test"][0],CFG["trade_test"][1],inclusive="left",tz="UTC")
        by_day=by_day.reindex(days,fill_value=0)
        rng=np.random.default_rng(2510)
        starts=rng.integers(len(days),size=(4000,(len(days)+1)//2))
        indices=((starts[:,:,None]+np.arange(2))%len(days)).reshape(4000,-1)[:,:len(days)]
        samples=by_day.to_numpy()[indices].sum(axis=1)
        ok=samples[:,2]>0
        interval=dict(net_95=np.quantile(samples[:,0],[.025,.975]).tolist(),win_rate_95=np.quantile(samples[ok,1]/samples[ok,2],[.025,.975]).tolist())
    from payoff_experiment import run_payoff
    payoff=run_payoff(bars,(model,priors,blend,thresholds))
    payload=dict(selected=selected,primary=primary,uncertainty=interval,events=event_result,pools=pool_result,payoff=payoff,
                 summary=all_stats,protocol=CFG)
    (OUT/"report.json").write_text(json.dumps(payload,indent=2,allow_nan=False))
    pd.DataFrame(all_stats).to_csv(OUT/"comparison.csv",index=False)
    pd.DataFrame(journal).drop(columns=["mfe_unit","mae_unit","mfe","mae"],errors="ignore").to_csv(OUT/"trades.csv",index=False)
    print("Development selection:",selected,"October:",primary,"interval:",interval,flush=True)
    return payload

if __name__=="__main__":
    experiment()
