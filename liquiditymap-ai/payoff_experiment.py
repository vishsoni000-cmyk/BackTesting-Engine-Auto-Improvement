"""Frozen two-net-R limit strategy, trained on trade outcomes and tested on a later month."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from backtest import CFG as COST, portfolio
from edge_events import ROOT,OUT,fit_detector
from edge_experiment import before,summary
from features import atr
from squeeze_monitor import SIDES,SYMBOLS,FEATURES,STEP,evidence

RULE=json.loads(Path("payoff_protocol.json").read_text())
X=FEATURES+["directional_trend","atr_bps","burst_score","active","eth"]

def target_for(entry,stop,direction,exit_cost):
    maker=COST["maker_fee_bps"]/10000
    net_loss=abs(entry-stop)+maker*entry+exit_cost*stop
    return (direction*entry+maker*entry+RULE["net_reward_multiple"]*net_loss)/(direction-exit_cost)


def fills(b,sym,detector,prior,alpha,volume):
    book=pd.read_parquet(ROOT/f"{sym}_depth.parquet")
    tape=b[["open","high","low","close"]].to_numpy()
    risk_series=atr(b).shift()
    ema=b.close.ewm(span=48).mean().shift()
    out=[]
    for side,sign in SIDES.items():
        f=evidence(b,side).dropna()
        f=f[(f.index>=pd.Timestamp(RULE["training_start"],tz="UTC")-STEP)&(f.index<pd.Timestamp(RULE["test_end"],tz="UTC"))]
        raw=detector.predict_proba(f[FEATURES])[:,1]
        ref=prior[sym,side]
        active=(f.move_atr>=1)&(f.oi_change<0)&(f.volume_ratio>=volume[sym])&(f.taker_pressure>0)
        alerts=active|((f.oi_build>0)&(f.funding_pressure>0)&(raw>ref))
        mask=alerts & (~alerts.shift(fill_value=False)|f.index.to_series().diff().ne(STEP))
        for j in np.flatnonzero(mask):
            ts=f.index[j];i=b.index.get_loc(ts);a=risk_series.iloc[i]
            if not np.isfinite(a) or a<=0:
                continue
            limit=tape[i-1,3]-sign*RULE["pullback_atr"]*a
            stop=limit-sign*RULE["stop_atr"]*a
            # The target and proposed order are known at the decision close.
            depth,band=before(book,ts,-sign)
            if depth is None:
                continue
            exit_cost=(COST["taker_fee_bps"]+COST["market_slippage_bps"]+band*20000/depth)/10000
            target=target_for(limit,stop,sign,exit_cost)
            if i+RULE["limit_lifetime_bars"]+RULE["max_hold_bars"]>len(b):
                continue
            for k in range(i,i+RULE["limit_lifetime_bars"]):
                extreme=tape[k,2] if sign==1 else tape[k,1]
                if sign*(extreme-limit)<0:
                    break
            else:
                continue
            for e in range(k,k+RULE["max_hold_bars"]):
                op,hi,lo,cl=tape[e];adverse=lo if sign==1 else hi; favorable=hi if sign==1 else lo
                if sign*(adverse-stop)<=0:
                    px,reason=(min(op,stop) if sign==1 else max(op,stop)),"stop"
                    break
                if (e>k or sign*(op-limit)<=0) and sign*(favorable-target)>=0:
                    px,reason=target,"target"
                    break
            else:
                px,reason=tape[e,3],"time"
            end=b.index[e]+STEP
            if not np.isfinite(tape[i:e+1]).all():continue
            exit_depth,exit_band=before(book,b.index[e],-sign)
            x=f.iloc[j].to_dict()
            x.update(directional_trend=sign*(tape[i-1,3]-ema.iloc[i])/a,atr_bps=a/limit*10000,
                     burst_score=alpha*raw[j]+(1-alpha)*ref,active=int(active.iloc[j]),eth=int(sym=="ETHUSDT"))
            out.append(dict(x,signal=ts,entry_time=b.index[k],exit_time=end,symbol=sym,minutes=5,setup="reclaim",
                            sign=sign,score=x["burst_score"],entry=limit,exit=px,stop=stop,target=target,
                            risk_unit=abs(limit-stop),entry_depth=None,entry_band_bps=0.,exit_depth=exit_depth,
                            exit_band_bps=exit_band,reason=reason,mfe_unit=0.,mae_unit=0.))
    return out

def run_payoff(bars=None,detector=None):
    bars=bars or {s:pd.read_parquet(ROOT/f"{s}.parquet").asfreq("5min") for s in SYMBOLS}
    if detector is None:
        detector=fit_detector(bars)[:4]
    funding={}; orders=[]
    for sym,b in bars.items():
        f=pd.read_parquet(ROOT/f"{sym}_funding.parquet")
        f["payment"]=f.funding*b.open.reindex(f.index,method="ffill",tolerance=STEP)
        funding[sym]=f
        orders.extend(fills(b,sym,*detector))
    # Label each hypothetical fill individually at the common starting balance.
    # Portfolio selection below still enforces a single concurrent position.
    for t in orders:
        t["win_label"]=int(portfolio([t],funding)[0]["net"]>0)
    def sample(start,end):
        lo,hi=(pd.Timestamp(RULE[k],tz="UTC") for k in (start,end))
        budget=STEP*(RULE["limit_lifetime_bars"]+RULE["max_hold_bars"])
        return pd.DataFrame([t for t in orders if lo<=t["signal"] and t["signal"]+budget<=hi])
    train=sample("training_start","validation_start")
    val=sample("validation_start","test_start")
    test=sample("test_start","test_end")
    model=make_pipeline(StandardScaler(),LogisticRegression(C=.2,max_iter=500)).fit(train[X],train.win_label)
    for frame in (val,test):
        frame["trade_probability"]=model.predict_proba(frame[X])[:,1]
        frame["score"]=frame.trade_probability
    grid=[]; logs=[]; result=[]
    for cutoff in [.35,.40,.45,.50]:
        t=portfolio(val[val.trade_probability>=cutoff].to_dict("records"),funding)
        grid.append(dict(cutoff=cutoff,**summary(t)))
    candidates=[x for x in grid if x["trades"]>=30]
    best=max(candidates,key=lambda x:x["expectancy_R"]) if candidates else None
    approved=bool(best and best["expectancy_R"]>0)
    for name,rows in [("All pullback fills",test),("Selected threshold (research)",test[test.trade_probability>=best["cutoff"]] if best else test.iloc[:0]),
                      ("Frozen validation policy",test[test.trade_probability>=best["cutoff"]] if approved else test.iloc[:0])]:
        for cost in [1,2]:
            t=portfolio(rows.to_dict("records"),funding,cost)
            result.append(dict(strategy=name,cost=cost,**summary(t)))
            logs.extend(dict(x,strategy=name,cost=cost) for x in t)
    report=dict(training_candidates=len(train),validation_candidates=len(val),test_candidates=len(test),
                chosen_cutoff=best["cutoff"] if best else None,validation_approved=approved,
                validation_grid=grid,november=result)
    (OUT/"payoff.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    pd.DataFrame(logs).drop(columns=["mfe_unit","mae_unit","mfe","mae"],errors="ignore").to_csv(OUT/"payoff_trades.csv",index=False)
    print(json.dumps(report,indent=1),flush=True)
    return report

if __name__=="__main__":
    run_payoff()
