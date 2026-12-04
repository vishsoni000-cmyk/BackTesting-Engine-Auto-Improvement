"""Replay archived decision-time forecasts. Run from the project directory."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from features import P
from ingest.collector import DATA, load_bars
from ingest.inspect_data import timeframes
from level_report import accepted

CFG = json.loads(Path("backtest_config.json").read_text())
OUT = Path("results/backtest")
KEYS = ["symbol","minutes","kind","side","distance_bin"]


def score_levels(data, markets):
    data = data.copy()
    data["side"] = np.sign(data.dist)
    data["distance_bin"] = np.floor(data.dist.abs()*2)
    data["accept"] = np.nan
    for key, rows in data[data.sweep.eq(1)].groupby(["symbol","minutes"]):
        bars = markets[key]
        ends = bars.index + pd.Timedelta(minutes=key[1])
        assert (ends.take(rows.bar.astype(int)) == rows.ts).all()
        closes = bars.close.to_numpy()
        span = P["reversal_horizon_minutes"]//key[1]
        data.loc[rows.index,"accept"] = [float(accepted(closes[i:i+span+1],level,a,side))
             for i,level,a,side in zip(rows.sweep_bar.astype(int),rows.level,rows.atr,rows.side)]
    tested, scores = [], []
    for fold in CFG["test_folds"]:
        test = data[data.fold.eq(fold)].copy()
        train = data[(data.fold<fold)&(data.label_end+pd.Timedelta(minutes=P["embargo_minutes"])<test.ts.min())]
        if train.empty:
            raise ValueError("No mature prior fold")
        train = train.sort_values("dist",key=abs).drop_duplicates(["ts",*KEYS])
        groups = train.groupby(KEYS)
        for label, original in [("sweep","p_sweep"),("reverse","p_reverse"),("accept","p_accept")]:
            prior = train[label].mean()
            if label=="accept":
                test[original]=prior
            stats = groups[label].agg(["sum","count"])
            rate = (stats["sum"]+CFG["prior_strength"]*prior)/(stats["count"]+CFG["prior_strength"])
            local = rate.reindex(pd.MultiIndex.from_frame(test[KEYS])).fillna(prior).to_numpy()
            test["adj_"+label]=(1-CFG["blend"])*test[original]+CFG["blend"]*local
            valid=test[label].notna()
            for method,col in [("original",original),("adjusted","adj_"+label)]:
                scores.append(dict(fold=fold,outcome=label,method=method,n=int(valid.sum()),
                                   brier=((test.loc[valid,col]-test.loc[valid,label])**2).mean()))
        tested.append(test)
    return pd.concat(tested),pd.DataFrame(scores)


def select(rows, method, setup):
    d=rows[rows.ts.dt.minute.mod(CFG["decision_interval_minutes"]).eq(0)].copy()
    if method=="protocol":
        if setup!="reclaim":
            return d.iloc[:0]
        d=d[(d.p_sweep>P["sweep_gate"])&(d.p_reverse>P["reversal_gate"])].copy()
    cond="reverse" if setup=="reclaim" else "accept"
    d["score"]=d.p_sweep*d["p_"+cond]
    if method=="adjusted":
        d["score"]=d.adj_sweep*d["adj_"+cond]
    if method=="distance":
        d["score"]=-d.dist.abs()
    return d.sort_values(["score","symbol","minutes","level"],ascending=[False,True,True,True]).drop_duplicates(["ts","symbol","minutes"])


def simulate(row,bars,setup):
    """Form the signal on a closed candle. Only subsequent bars may fill it."""
    idx=bars.index
    dt=pd.Timedelta(minutes=row.minutes)
    i=idx.get_indexer([row.ts])[0]  # first open after forecast
    if i<0:
        return
    n=P["sweep_horizon_minutes"]//row.minutes
    h=CFG["max_hold_minutes"]//row.minutes
    side,level,a=row.side,row.level,row.atr
    op,hi,lo,cl=[bars[c].to_numpy() for c in ("open","high","low","close")]
    outer=hi if side>0 else lo
    crossed=np.flatnonzero(side*(outer[i:i+n]-level)>=P["penetration_atr"]*a)
    if not len(crossed):
        return
    sweep=i+crossed[0]
    wick=outer[sweep]
    count=0
    for j in range(sweep,min(len(idx)-1,sweep+n+1)):
        wick=max(wick,outer[j]) if side>0 else min(wick,outer[j])
        away=side*(cl[j]-level)
        if setup=="reclaim":
            if side*(wick-level)>=a:
                return
            if away<0:
                break
        else:
            if away<0:
                return
            count=count+1 if away>0 else 0
            if count>=2 and away>=a:
                break
    else:
        return
    direction=-side if setup=="reclaim" else side
    k=j+1
    if setup=="reclaim":
        stop=wick+side*CFG["stop_buffer_atr"]*a
        target=row.target
        if not np.isfinite(target) or direction*(target-level)<=0:
            return
        for k in range(k,min(len(idx),k+CFG["limit_lifetime_bars"])):
            if direction*(op[k]-stop)<=0:  # opened through invalidation
                return
            if (lo[k]<level if direction>0 else hi[k]>level):
                break
        else:
            return
        entry=level  # no price improvement credited
        at_open=direction*(op[k]-level)<=0
    else:
        entry=op[k]
        stop=level-direction*CFG["stop_buffer_atr"]*a
        target=entry+direction*CFG["continuation_reward_r"]*abs(entry-stop)
        at_open=True
    risk=direction*(entry-stop)
    if risk<=0 or direction*(target-entry)<=0 or k+h>len(idx):
        return
    best=worst=0.
    for e in range(k,k+h):
        favorable=hi[e] if direction>0 else lo[e]
        adverse=lo[e] if direction>0 else hi[e]
        if e>k and direction*(op[e]-stop)<=0:
            price,reason=op[e],"gap stop"
        elif direction*(adverse-stop)<=0:
            price,reason=stop,"stop"
        elif (e>k or at_open) and direction*(favorable-target)>=0:
            price,reason=target,"target"
        elif e==k+h-1:
            price,reason=cl[e],"timeout"
        else:
            if e>k or at_open:
                best=max(best,direction*(favorable-entry))
            worst=max(worst,-direction*(adverse-entry))
            continue
        best=max(best,direction*(price-entry))
        worst=max(worst,-direction*(price-entry))
        break
    if idx[e]-idx[i]!=(e-i)*dt:
        return
    return dict(signal=row.ts,sweep_time=idx[sweep]+dt,confirmed=idx[j]+dt,entry_time=idx[k],
                exit_time=idx[e]+dt,symbol=row.symbol,minutes=row.minutes,fold=row.fold,setup=setup,
                direction="long" if direction>0 else "short",sign=direction,kind=row.kind,level=level,
                entry=entry,exit=price,stop=stop,target=target,reason=reason,risk_unit=risk,
                mfe_unit=best,mae_unit=worst,planned_R=direction*(target-entry)/risk,
                confluence=row.confluence,trend="trend" if abs(row.trend1)>=1 else "range",
                volatility="high" if row.high_vol else "low",p_sweep=row.p_sweep,p_reverse=row.p_reverse,
                p_accept=row.p_accept,adjusted_sweep=row.adj_sweep,adjusted_reverse=row.adj_reverse,
                adjusted_accept=row.adj_accept,score=row.score)


def portfolio(proposals,funding,cost_scale=1):
    equity=CFG["capital_usdt"]
    ledger=[]
    busy=None
    for t in sorted(proposals,key=lambda x:(x["entry_time"],x["signal"],-x["score"],x["symbol"],x["minutes"])):
        if equity<=0 or (busy is not None and t["entry_time"]<busy):
            continue
        qty=min(equity*CFG["risk_fraction"]/t["risk_unit"],equity*CFG["max_leverage"]/t["entry"])
        entry,exit=t["entry"],t["exit"]
        gross=qty*t["sign"]*(exit-entry)
        maker=t["setup"]=="reclaim"
        fee=qty*(entry*(CFG["maker_fee_bps"] if maker else CFG["taker_fee_bps"])+exit*CFG["taker_fee_bps"])*cost_scale/10000
        slip=qty*((0 if maker else entry)+exit)*CFG["market_slippage_bps"]*cost_scale/10000
        # Optional linear impact inside the narrowest historical depth band.
        for price,leg in [(entry,"entry"),(exit,"exit")]:
            depth=t.get(leg+"_depth")
            if depth is not None and depth>0:
                slip+=qty*price*(qty*price/depth)*t[leg+"_band_bps"]*cost_scale/10000
        rates=funding[t["symbol"]]
        carry=qty*t["sign"]*sum(rates.loc[(rates.index>t["entry_time"])&(rates.index<=t["exit_time"]),"payment"])
        net=gross-fee-slip-carry
        risk=qty*t["risk_unit"]
        equity+=net
        ledger.append(dict(t,qty=qty,gross=gross,fees=fee,slippage=slip,funding=carry,net=net,
                           risk=risk,R=net/risk,equity=equity,volume_usdt=qty*(entry+exit),
                           mfe=qty*t["mfe_unit"],mae=qty*t["mae_unit"],
                           hold=(t["exit_time"]-t["entry_time"]).total_seconds()/60))
        busy=t["exit_time"]
    return ledger


def main():
    import argparse
    from backtest_report import publish
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-date",type=str,help="First UTC signal date to include")
    parser.add_argument("--through-date",type=str,help="Last UTC signal date to include")
    parser.add_argument("--squeeze-only",action="store_true",help="Replay the squeeze detector and refresh its journal sections")
    parser.add_argument("--edge",action="store_true",help="Run the fixed-date 2R study and refresh the journal")
    parser.add_argument("--legacy",action="store_true",help="Replay the original archived forecasts")
    parser.add_argument("--strategy-config",help="Run the strategy critic with a custom protocol JSON")
    args=parser.parse_args()
    historical=args.legacy or args.squeeze_only or args.edge or args.from_date or args.through_date
    if historical and args.strategy_config:
        parser.error("Choose a strategy protocol or an archived experiment")
    if not historical:
        from strategy_lab import run
        run(args.strategy_config or "strategy_protocol.json")
        return
    if args.edge:
        if args.from_date or args.through_date or args.squeeze_only:
            parser.error("The edge experiment uses the fixed dates in edge_protocol.json")
        from edge_experiment import experiment
        from backtest_report import refresh_journal
        experiment()
        refresh_journal()
        return
    OUT.mkdir(exist_ok=True,parents=True)
    markets,funding={},{}
    for symbol in P["symbols"]:
        bars=load_bars(symbol)
        for minutes in P["execution_minutes"]:
            markets[symbol,minutes]=timeframes(bars,minutes)
        f=pd.read_parquet(DATA/"funding"/f"{symbol}.parquet")
        f.index=pd.to_datetime(f.fundingTime,unit="ms",utc=True)
        mark=bars.open.reindex(f.index,method="ffill",tolerance=pd.Timedelta(minutes=5))
        f["payment"]=f.funding*mark
        funding[symbol]=f
    from squeeze_backtest import run as replay_squeezes
    from backtest_report import refresh_journal
    replay_squeezes(funding,args.from_date,args.through_date)
    if args.squeeze_only:
        refresh_journal()
        return
    rows,scores=score_levels(pd.read_parquet("results/predictions.parquet"),markets)
    # Freeze training and forecasts before filtering the execution period.
    if args.from_date:
        rows=rows[rows.ts>=pd.Timestamp(args.from_date,tz="UTC")]
    if args.through_date:
        rows=rows[rows.ts<pd.Timestamp(args.through_date,tz="UTC")+pd.Timedelta(days=1)]
    if rows.empty:
        refresh_journal()
        print("Squeeze report refreshed. Selected dates have no held-out liquidity-level forecasts.")
        return
    trades=[]; counts=[]
    for method in CFG["methods"]:
        for setup in CFG["setups"]:
            if method=="protocol" and setup=="acceptance":
                continue
            candidates=select(rows,method,setup)
            proposals=[]
            for row in candidates.itertuples():
                trade=simulate(row,markets[row.symbol,row.minutes],setup)
                if trade:
                    proposals.append(trade)
            for cost in [1,2]:
                logs=portfolio(proposals,funding,cost)
                trades.extend(dict(t,method=method,cost=cost) for t in logs)
                counts.append(dict(method=method,setup=setup,cost=cost,decisions=len(candidates),fills=len(logs)))
    if not trades:
        refresh_journal()
        print("No filled trades for the selected period. Previous reports are retained.")
        return
    publish(pd.DataFrame(trades),scores,pd.DataFrame(counts),rows.ts.min(),rows.ts.max())
if __name__=="__main__":
    main()
