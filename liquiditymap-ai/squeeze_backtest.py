"""Replay the frozen monitor on closed bars and score covered forced-order windows."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from features import atr
from ingest.collector import load_liquidations
from liqmap.reconstruct import LiqParams, LiquidationMap, PROFILES
from squeeze_monitor import DATA, FEATURES, SIDES, STEP, SYMBOLS, evidence, event_notional, inputs, stage, train

HORIZON = pd.Timedelta(minutes=15)
DEST = Path("results/backtest")
MODEL = Path("results/squeezes/detector.joblib")


def market_exit(path, direction, risk):
    """Enter at the first open, stop one ATR away, otherwise exit at third close."""
    entry = path[0,0]
    stop = entry-direction*risk
    for i,(op,high,low,close) in enumerate(path):
        adverse = low if direction==1 else high
        if direction*(adverse-stop)<=0:
            return i, min(op,stop) if direction==1 else max(op,stop), "stop"
    return len(path)-1,close,"15m horizon"


def archive_events(symbol):
    # Only complete imported archive dates can establish a zero-event window.
    return {pd.Timestamp(p.stem,tz="UTC"):pd.read_parquet(p)
            for p in sorted((DATA/"archive"/symbol).glob("*.parquet"))}


def pool_map(bars, stamps, symbol):
    cfg=json.loads(Path(f"results/{symbol}_map.json").read_text())
    stamps=set(t for t in stamps if t>=pd.Timestamp(cfg["fit_end"]))
    pools={}
    if not stamps:
        return pools
    data=bars.loc[bars.index<max(stamps)].dropna(subset=["close","oi","funding"])
    params=LiqParams(weights=PROFILES[cfg["profile"]],beta=cfg["beta"],mmr=cfg["mmr"],w_fund=cfg["w_fund"])
    for _,block in data.groupby(data.index.to_series().diff().ne(STEP).cumsum()):
        def capture(i, ledger):
            ts=block.index[i]+STEP
            if ts not in stamps or i+1<864:
                return
            px=block.close.iloc[i]
            clusters=ledger.clusters(px,px*.0005)
            for side,sign in SIDES.items():
                eligible=clusters[(clusters.side==side+"_liq") & ((clusters.price-px)*sign>0)]
                if len(eligible):
                    pools[ts,side]=eligible.loc[eligible.dist_pct.abs().idxmin(),"price"]
        LiquidationMap(params).run(block,on_bar=capture)
    return pools


def replay(bundle,symbol,begin,end):
    bars=inputs(symbol)
    tape=bars[["open","high","low","close"]].to_numpy()
    ranges=atr(bars).shift().to_numpy()
    archives=archive_events(symbol)
    live=load_liquidations(symbol)
    if len(live):
        live_days=pd.to_datetime(live.ts,unit="ms",utc=True).dt.floor("D")
        live=live.loc[~live_days.isin(archives)]
    stamps=[t for day in archives for t in pd.date_range(day,periods=96,freq="15min")
            if begin<=t<end and t+HORIZON<=bars.index[-1]+STEP]
    pools=pool_map(bars,stamps,symbol)
    proposals=[]; records=[]
    for side,sign in SIDES.items():
        key=symbol+" "+side
        prior=bundle["priors"][key]
        amounts={day:event_notional(frame,side).resample("5min").sum()
                 for day,frame in archives.items()}
        observed_series=pd.concat([*amounts.values(),event_notional(live,side)]).sort_index()
        recent_by_time=observed_series.resample("5min").sum().rolling(3,min_periods=1).sum()
        recent_by_time.index+=STEP
        d=evidence(bars,side).dropna()
        d=d[(d.index>=begin)&(d.index<end)&(d.index+HORIZON<=bars.index[-1]+STEP)]
        if d.empty:
            continue
        prob=bundle["model"].predict_proba(d[FEATURES])[:,1]
        previous_alert=None
        for x,p,i in zip(d.itertuples(),prob,bars.index.get_indexer(d.index)):
            ts=x.Index
            path=tape[i:i+3]
            if i<1 or len(path)!=3 or not np.isfinite(path).all() or not ranges[i]>0:
                continue
            day=ts.floor("D")
            covered=day in amounts and ts+HORIZON<=day+pd.Timedelta(days=1)
            # Past and future event windows never share an event.
            recent=recent_by_time.get(ts,0.)
            state=stage(x,p,prior,recent)
            active="progress" in state
            watch=state.startswith("Developing")
            rule=x.oi_build>0 and x.funding_pressure>0
            observed=np.nan
            burst=np.nan
            pool=pools.get((ts,side),np.nan)
            if covered:
                observed=amounts[day].loc[ts:ts+HORIZON-STEP].sum()
                burst=int(observed>=bundle["thresholds"][key])
            extreme=path[:,1].max() if sign==1 else path[:,2].min()
            records.append(dict(ts=ts,symbol=symbol,side=side,state=state,alert=watch or active,
                                probability=p,prior=prior,threshold=bundle["thresholds"][key],observed=observed,
                                burst=burst,pool=pool,pool_hit=int(sign*(extreme-pool)>=0) if pd.notna(pool) else np.nan,
                                price_move_bps=10000*sign*(path[-1,3]/path[0,0]-1)))
            strategies=[]
            if rule:
                strategies.append("Crowding rule only")
            if watch:
                strategies.append("Developing watch")
            if active:
                strategies.append("Squeeze in progress")
            if watch or active:
                strategies.append("All detector alerts")
                if previous_alert!=ts-STEP:
                    strategies.append("First alert per episode")
                previous_alert=ts
            if not strategies:
                continue
            e,exit_price,reason=market_exit(path,sign,ranges[i])
            move=sign*(exit_price-path[0,0])
            for strategy in strategies:
                proposals.append(dict(strategy=strategy,signal=ts,entry_time=ts,exit_time=ts+(e+1)*STEP,
                                      score=0 if strategy=="Crowding rule only" else p,symbol=symbol,minutes=5,
                                      entry=path[0,0],exit=exit_price,stop=path[0,0]-sign*ranges[i],sign=sign,
                                      exposed_side=side,setup="squeeze",state=state,risk_unit=ranges[i],reason=reason,
                                      probability=p,mfe_unit=max(0,move),mae_unit=max(0,-move)))
    return records,proposals


def run(funding,from_date=None,through_date=None):
    from backtest import portfolio
    if not MODEL.exists():
        train("2026-11-01")
    bundle=joblib.load(MODEL)
    cutoff=pd.Timestamp(bundle["day"],tz="UTC")+pd.Timedelta(hours=12)
    begin=max(pd.Timestamp(from_date,tz="UTC"),cutoff) if from_date else cutoff
    end=pd.Timestamp(through_date,tz="UTC")+pd.Timedelta(days=1) if through_date else pd.Timestamp.now(tz="UTC")
    records=[]; proposals=[]
    for symbol in SYMBOLS:
        rec,orders=replay(bundle,symbol,begin,end)
        records.extend(rec); proposals.extend(orders)
    d=pd.DataFrame(records)
    if d.empty:
        raise ValueError("No complete post-training squeeze replay windows for the requested dates")
    v=d[d.burst.notna() & d.ts.dt.minute.mod(15).eq(0)]
    metrics=[]
    for name,g in [("All windows",v),*list(v.groupby("state")),
                   *((s+" "+k,g) for (s,k),g in v.groupby(["symbol","side"]))]:
        if g.empty:
            continue
        metrics.append(dict(group=name,windows=len(g),bursts=int(g.burst.sum()),hit_rate=g.burst.mean(),
                            mean_forecast=g.probability.mean(),brier=brier_score_loss(g.burst,g.probability),
                            base_brier=brier_score_loss(g.burst,g.prior),
                            auc=roc_auc_score(g.burst,g.probability) if g.burst.nunique()==2 else None))
    journal=[]; totals=[]
    for strategy in ("Crowding rule only","Developing watch","Squeeze in progress","All detector alerts","First alert per episode"):
        orders=[p for p in proposals if p["strategy"]==strategy]
        for cost in (1,2):
            trades=portfolio(orders,funding,cost)
            journal.extend(dict(t,cost=cost) for t in trades)
            net=np.array([t["net"] for t in trades])
            gross=sum(t["gross"] for t in trades)
            assert all(a["exit_time"]<=b["entry_time"] for a,b in zip(trades,trades[1:]))
            assert all(np.isclose(t["net"],t["gross"]-t["fees"]-t["slippage"]-t["funding"]) for t in trades)
            pnl_path=np.r_[0.,net.cumsum()]
            totals.append(dict(strategy=strategy,cost=cost,signals=len(orders),trades=len(trades),gross=gross,
                               execution_and_funding=gross-net.sum(),net=net.sum(),
                               max_drawdown_usdt=float((pnl_path-np.maximum.accumulate(pnl_path)).min()),
                               expectancy_R=float(np.mean([t["R"] for t in trades])) if trades else None,
                               win_pct=100*(net>0).mean() if len(net) else None))
    payload=dict(start=d.ts.min().isoformat(),end=d.ts.max().isoformat(),coverage_days=v.ts.dt.date.nunique(),
                 scored=len(v),alerted=int(v.alert.sum()),hits=int(v.loc[v.alert,"burst"].sum()),
                 bursts=int(v.burst.sum()),pool_windows=int(v.pool_hit.count()),pool_hits=int(v.pool_hit.sum()),
                 metrics=metrics,portfolios=totals)
    payload["improvements"]=improvements(payload)
    DEST.mkdir(exist_ok=True,parents=True)
    d.to_parquet(DEST/"squeeze_replay.parquet",index=False)
    v.to_csv(DEST/"squeeze_event_windows.csv",index=False)
    pd.DataFrame(journal).drop(columns=["mfe","mae","mfe_unit","mae_unit"],errors="ignore").to_csv(DEST/"squeeze_trades.csv",index=False)
    (DEST/"squeeze_report.json").write_text(json.dumps(payload,indent=2,allow_nan=False))
    print(pd.DataFrame(totals).to_string(index=False),flush=True)
    return payload


def improvements(r):
    plans=[]
    def add(title,evidence,steps):
        plans.append(dict(title=title,evidence=evidence,steps=steps))
    add("Expand verified forced-order coverage",
        f"{r['coverage_days']} archive days contributed {r['scored']} nonoverlapping market/side windows and {r['bursts']} bursts.",
        ["Keep collecting both symbols. Record WebSocket connection intervals and disconnects alongside forced orders.",
         "Import complete archive dates. Reconcile volume and event counts per market, side and UTC day. Mark gaps unknown.",
         "Freeze the earliest dates for training, reserve later whole days for calibration and leave the newest days untouched.",
         "Rerun the engine and report precision, recall and paired Brier differences by market and side, with uncertainty resampled by UTC day."])
    if r["metrics"]:
        m=r["metrics"][0]
        add("Test probability calibration" if m["brier"]>=m["base_brier"] else "Check calibration stability",
            f"Model Brier {m['brier']:.4f}, market/side base-rate Brier {m['base_brier']:.4f}. Mean prediction {m['mean_forecast']:.1%}, observed {m['hit_rate']:.1%}.",
            ["Save predictions with the as-of time, side, training cutoff and fixed burst threshold.",
             "On earlier calibration days, compare the frozen detector with a shrinkage blend toward the market/side base rate. Choose the blend using only those days.",
             "Freeze the blend and compare both forecasts on identical later windows. Count each 15-minute outcome once per market and side.",
             "Adopt the change only if paired Brier improves on untouched dates and reliability by side does not materially deteriorate."])
        add("Test which alerts deserve attention",
            f"The monitor flagged {r['alerted']} covered windows and caught {r['hits']} of {r['bursts']} observed bursts.",
            ["Review missed bursts and false alarms separately for developing watches and active squeezes.",
             "Compare funding, OI buildup, OI decline, volume ratio and directional price move before each group. Use only inputs available before the outcome.",
             "Try one change at a time on development dates, such as a market-specific volume percentile. Log every variant and freeze its threshold.",
             "On later dates compare recall at the same alert count. Report false alerts per market-day and sample counts as well as precision."])
    if r.get("pool_windows",0):
        add("Check whether the projected pool is reachable",
            f"{r['pool_hits']} of {r['pool_windows']} nearest eligible reconstructed pools were crossed within fifteen minutes on covered archive windows.",
            ["Measure each pool's distance in ATR at forecast time. Bin the observations by distance and side and count future touches.",
             "Compare the current top-mass peaks with nearer density peaks on development dates, matching the distance distribution against random levels.",
             "Keep separate labels for touching the pool and generating a burst of forced orders. Measure both at 15 minutes and at a separately declared longer horizon.",
             "Freeze one horizon and peak-selection rule. On later days require better touch prediction than distance alone and report how often touches coincide with forced orders."])
    base=next(x for x in r["portfolios"] if x["strategy"]=="All detector alerts" and x["cost"]==1)
    stress=next(x for x in r["portfolios"] if x["strategy"]=="All detector alerts" and x["cost"]==2)
    add("Measure whether a squeeze can pay for execution",
        f"All alerts produced {base['trades']} simulated trades, gross {base['gross']:,.2f} USDT, net {base['net']:,.2f}, and net {stress['net']:,.2f} at doubled execution costs.",
        ["Join each fill to the spread and depth observable immediately before the simulated order. Flag missing depth explicitly.",
         "Estimate round-trip cost by symbol and size. Using development days, estimate the subsequent favorable excursion in basis points for each alert class.",
         "Test a fixed minimum expected-move-to-cost ratio on later dates with the same exposure, time stop and position sizing as the current replay.",
         "Compare net expectancy, trade count and drawdown against both the current detector and the crowding-only control at normal and doubled costs before changing the live rules."])
    first=next((x for x in r["portfolios"] if x["strategy"]=="First alert per episode" and x["cost"]==1),None)
    if first:
        add("Test suppressing repeated alerts",
            f"First-alert entries produced {first['trades']} fills and {first['net']:,.2f} USDT net versus {base['trades']} and {base['net']:,.2f} for repeated entries. This is an exploratory same-period comparison.",
            ["Define one episode as consecutive five-minute alerts for the same market and exposed side. A change from watch to active continues the episode.",
             "Emit the first trading signal only. Keep later alerts as state updates. Re-arm when an intervening closed bar lacks an alert.",
             "Freeze this rule, replay the next unseen date block with identical costs, and compare against repeated entries and staying in cash.",
             "Check net expectancy per trade and net return per day together. Fewer loss-making trades alone does not establish a profitable signal."])
    return plans
