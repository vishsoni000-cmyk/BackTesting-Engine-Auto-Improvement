"""Research sample validation, trade attribution and offline report publishing."""
from itertools import groupby
from pathlib import Path
import json
import math

import numpy as np
import pandas as pd

from .provenance import journal_provenance
from .cost_stress import with_cost_stress


def check_sample(times):
    intervals = times.diff().dropna()
    if intervals.empty or intervals.nunique()!=1 or intervals.iloc[0]<=pd.Timedelta(0):
        raise ValueError("Research requires uninterrupted, equally spaced crypto candles.")
    step=intervals.iloc[0]
    if step>pd.Timedelta(days=1) or times.iloc[-1]+step<times.iloc[0]+pd.DateOffset(months=6):
        raise ValueError("Research requires at least six calendar months of daily or finer candles.")


def ratio(a,b):
    return float(a/b) if b and np.isfinite(b) else None


def critique_entries(records, split):
    """Fit a one-split return regression tree on completed development trades."""
    df=pd.DataFrame(records)
    if len(df)<60:
        return "The entry-condition model needs more completed trades to compare subgroups."
    df["bps"]=10000*df.net/(df.buy*df.qty)
    train=df.loc[pd.to_datetime(df.exit,utc=True)<split]
    test=df.loc[pd.to_datetime(df.entry,utc=True)>=split]
    best=None
    for feature in ("range_pct","volume_ratio"):
        known=train[[feature,"bps"]].dropna()
        for threshold in known[feature].quantile([.25,.5,.75]).unique():
            low=known.loc[known[feature]<=threshold,"bps"]
            high=known.loc[known[feature]>threshold,"bps"]
            if min(len(low),len(high))<20:
                continue
            gain=len(low)*len(high)/len(known)*(low.mean()-high.mean())**2
            if best is None or gain>best[0]:
                best=(gain,feature,threshold,low.mean()<high.mean(),min(low.mean(),high.mean()))
    if best is None or best[4]>=0:
        return "Development trades produced no supported losing entry subgroup."
    _,feature,threshold,weak_low,_=best
    known=test.dropna(subset=[feature])
    weak=known[feature]<=threshold if weak_low else known[feature]>threshold
    bad,rest=known.loc[weak,"bps"],known.loc[~weak,"bps"]
    condition=f"{feature} {'<=' if weak_low else '>'} {threshold:.4f}"
    if min(len(bad),len(rest))<15:
        return f"Insufficient later fills to validate the learned condition {condition}. Collect another sample."
    verdict="Test skipping this group in a fresh replay" if bad.mean()<min(0,rest.mean()) else "Discard this filter"
    return (f"Development fills through {split.date()} identified {condition}. Later fills in this group "
            f"averaged {bad.mean():+.1f} net basis points ({len(bad)} trades), versus {rest.mean():+.1f} "
            f"for {len(rest)} others. {verdict}. These are fixed-ledger subgroup means.")


def analyze(bars,result,strategy):
    candles=bars.set_index("timestamp")
    curve=result.equity_curve.set_index("timestamp")
    pnl=result.final_equity-result.initial_cash
    draw=curve.equity-curve.equity.cummax()
    daily=pd.DataFrame(index=curve.resample("D").last().index)
    daily["equity"]=curve.equity.resample("D").last()
    daily["drawdown"]=draw.resample("D").min()
    daily["change"]=daily.equity.diff().fillna(daily.equity.iloc[0]-result.initial_cash)
    daily["realized_gross"]=0.
    daily["closes"]=0
    worst=pd.Series(np.nan,index=curve.index)
    best=worst.copy()
    fills=result.trades
    prior_range=(100*(candles.high-candles.low)/candles.close).shift()
    prior_volume=(candles.volume/candles.volume.shift().rolling(20).mean().replace(0,np.nan)).shift()
    records=[]
    open_net=0.
    # A campaign starts on the first buy from flat and ends when inventory reaches zero.
    starts = curve.position.ne(0) & curve.position.shift(fill_value=0).eq(0)
    campaign = starts.cumsum()
    for _, group in fills.groupby(fills.timestamp.map(campaign), sort=False):
        entry = group.iloc[0]
        last = group.iloc[-1]
        closed = curve.at[last.timestamp, "quantity"] == 0
        end = last.timestamp if closed else curve.index[-1]
        window = candles.loc[entry.timestamp:end]
        marks = curve.loc[window.index]
        buys = group[group.side=="buy"]
        sells = group[group.side=="sell"]
        side = 1 if entry.side=="buy" else -1
        opening, closing = (buys,sells) if side==1 else (sells,buys)
        qty = opening.quantity.sum()
        buy = opening.notional.sum()/qty
        fee = group.fee.sum()
        start_cash = curve.cash.shift(fill_value=result.initial_cash).at[entry.timestamp]
        cumulative_fees = group.set_index("timestamp").fee.reindex(window.index,fill_value=0).cumsum()
        before_mark = marks.cash-start_cash+cumulative_fees
        worst.loc[window.index] = before_mark + (window.low if side==1 else window.high)*marks.quantity
        best.loc[window.index] = before_mark + (window.high if side==1 else window.low)*marks.quantity
        gross = sells.notional.sum()-buys.notional.sum()+marks.quantity.iloc[-1]*marks.close.iloc[-1]
        basis = inventory = 0.
        for fill in group.itertuples():
            if fill.side == entry.side:
                basis = (basis*inventory+fill.notional)/(inventory+fill.quantity)
                inventory += fill.quantity
            else:
                daily.loc[fill.timestamp.floor("D"),"realized_gross"] += side*(fill.price-basis)*fill.quantity
                inventory -= fill.quantity
        if not closed:
            open_net = gross-fee
            break
        price = closing.notional.sum()/closing.quantity.sum()
        mae=max(0.,-gross,-float(worst.loc[window.index].min()))
        mfe=max(0.,gross,float(best.loc[window.index].max()))
        # Optional entry-time plan supplied by a strategy. No simulated stop is implied.
        plan={}
        if hasattr(strategy,"directional_plan"):
            prior=candles.index.get_loc(entry.timestamp)-1
            plan=strategy.directional_plan(prior,entry.price,side)
        elif hasattr(strategy,"entry_plan"):
            prior=candles.index.get_loc(entry.timestamp)-1
            plan=strategy.entry_plan(candles.iloc[prior],entry.price) or {}
        stop=plan.get("stop")
        target=plan.get("target")
        risk=side*(buy-stop)*qty if stop is not None and stop>0 and side*(buy-stop)>0 else None
        net=gross-fee
        records.append(dict(entry=entry.timestamp.isoformat(),exit=end.isoformat(),
            buy=buy,sell=price,qty=qty,gross=gross,fees=fee,net=net,
            hold=(end-entry.timestamp).total_seconds()/60,mfe=mfe,mae=mae,
            R=ratio(net,risk),planned_R=ratio(side*(target-buy)*qty,risk) if target is not None else None,
            stop=stop,target=target,tag=str(plan.get("tag","Unassigned")),
            range_pct=prior_range[entry.timestamp] if np.isfinite(prior_range[entry.timestamp]) else None,
            volume_ratio=prior_volume[entry.timestamp] if np.isfinite(prior_volume[entry.timestamp]) else None))
        daily.loc[end.floor("D"),"closes"]+=1
    daily["worst_open"]=worst.resample("D").min()
    daily["best_open"]=best.resample("D").max()
    from .research import data_hash
    report=summarize(result,strategy,curve,daily,records,open_net)
    if hasattr(strategy,"directional_plan"):
        direction=report["metrics"]["Hold & direction"]
        direction.pop("Short trades (spot)")
        for label in ("Long","Short"):
            subset=[t for t in records if t["tag"]==label]
            direction[label+" trades"]=len(subset)
            direction[label+" closed P&L"]=sum(t["net"] for t in subset)
    report["data_hash"]=data_hash(bars)
    return report


def summarize(result,strategy,curve,daily,records,open_net):
    fills=result.trades
    pnl=result.final_equity-result.initial_cash
    draw=curve.equity-curve.equity.cummax().clip(lower=result.initial_cash)
    net=np.array([t["net"] for t in records])
    wins=net[net>0]
    losses=net[net<0]
    def avg(values):
        return float(np.mean(values)) if len(values) else None
    def values(key,subset=records):
        return [t[key] for t in subset if t[key] is not None]
    def streak(sign):
        return max((sum(1 for _ in g) for k,g in groupby(np.sign(net)) if k==sign),default=0)
    win=ratio(len(wins),len(net))
    payoff=ratio(avg(wins) or 0,-(avg(losses) or 0))
    pf=ratio(wins.sum(),-losses.sum())
    fees=float(fills.fee.sum())
    sd=net.std(ddof=1) if len(net)>1 else None
    daily_returns=daily.equity.pct_change().fillna(daily.change.iloc[0]/result.initial_cash)
    dr=daily_returns.to_numpy()
    # Seven-day moving blocks preserve short-range dependence.
    rng=np.random.default_rng(814)
    starts=rng.integers(0,len(dr)-6,size=(1200,math.ceil(len(dr)/7)))
    draws=dr[(starts[:,:,None]+np.arange(7)).reshape(1200,-1)[:,:len(dr)]]
    positive=100*np.mean(draws.mean(axis=1)>0)
    x=np.arange(len(daily))
    y=np.log(daily.equity.to_numpy())
    slope,intercept=np.polyfit(x,y,1)
    se=np.sqrt(np.sum((y-(slope*x+intercept))**2)/(len(x)-2)/sum((x-x.mean())**2))
    rs=values("R")
    won=[t for t in records if t["net"]>0]
    lost=[t for t in records if t["net"]<0]
    total_dd=float(draw.min())
    metrics={
        "Account":{"Net P&L":pnl,"Gross P&L at fill prices":pnl+fees,"Fees":fees,"Open net P&L":open_net,
                   "Closed net P&L":net.sum(),"Volume (base units)":fills.quantity.sum(),"Turnover (USDT)":fills.notional.sum()},
        "Trade outcomes":{"Closed trades":len(net),"Wins":len(wins),"Losses":len(losses),"Scratches":sum(net==0),
                         "Win %":100*win if win is not None else None,"Expectancy / trade":avg(net),
                         "Average win":avg(wins),"Average loss":avg(losses),"Largest win":max(wins,default=None),"Largest loss":min(losses,default=None)},
        "Ratios":{"Profit factor":pf,"Realized reward / risk":payoff,"Kelly %":100*(win-(1-win)/payoff) if payoff and win is not None else None,
                  "Trade P&L standard deviation":sd,"SQN (R)":ratio(np.mean(rs)*np.sqrt(len(rs)),np.std(rs,ddof=1)) if len(rs)>1 else None,
                  "Sharpe (daily, annualized)":ratio(dr.mean()*np.sqrt(365),dr.std(ddof=1)),
                  "Sortino (daily, annualized)":ratio(dr.mean()*np.sqrt(365),np.sqrt(np.mean(np.minimum(dr,0)**2))),
                  "K-ratio (daily log-equity slope / SE)":ratio(slope,se) if np.ptp(y)>0 else None,
                  "Bootstrap positive mean return %":positive},
        "Path":{"Max drawdown (USDT)":total_dd,"Max drawdown %":100*(curve.equity/curve.equity.cummax()-1).min(),
                "Recovery factor":ratio(pnl,-total_dd),"Positive days %":100*(daily.change>0).mean(),"Max win streak":streak(1),"Max loss streak":streak(-1)},
        "Hold & direction":{"Mean hold (min)":avg(values("hold")),"Winning hold (min)":avg(values("hold",won)),
                            "Losing hold (min)":avg(values("hold",lost)),"Long closed P&L":net.sum(),"Short trades (spot)":0},
        "Risk & excursion":{"R-covered trades":len(rs),"R coverage %":ratio(100*len(rs),len(net)),"Expectancy R":avg(rs),
            "Average win R":avg(values("R",won)),"Average loss R":avg(values("R",lost)),
            "Losses within 1R %":avg([100*(r>=-1) for r in values("R",lost)]),
            "Average planned R":avg(values("planned_R")),"Average MFE":avg(values("mfe")),"Average MAE":avg(values("mae")),
            "MFE / MAE":ratio(sum(values("mfe")),sum(values("mae"))),
            "Mean gross exit / MFE %":avg([100*t["gross"]/t["mfe"] for t in records if t["mfe"]>0]),
            "MFE on losers":avg(values("mfe",lost)),"MAE on winners":avg(values("mae",won)),"MAE on losers":avg(values("mae",lost))}}
    if "slippage" in fills:
        metrics["Account"]["Slippage included in fill prices"] = float(fills.slippage.sum())
        for role in ("maker", "taker"):
            metrics["Account"][role.capitalize()+" fees"] = float(fills.loc[fills.liquidity==role, "fee"].sum())
    assert np.isclose(net.sum()+open_net,pnl,atol=1e-6)
    assert np.isclose(daily.change.sum(),pnl,atol=1e-6)
    metrics["Account"]["Fees / absolute gross P&L %"]=ratio(100*fees,abs(pnl+fees))
    metrics["Trade outcomes"]["Win % excluding scratches"]=ratio(100*len(wins),len(wins)+len(losses))
    planned=[t for t in records if t["planned_R"] is not None]
    metrics["Risk & excursion"]["Realized R met plan %"]=avg([100*(t["R"]>=t["planned_R"]) for t in planned])
    misfires=[t for t in lost if t["mfe"]==0]
    metrics["Risk & excursion"]["Losing trades with zero MFE"]=len(misfires)
    metrics["Risk & excursion"]["Zero-MFE loss total"]=sum(t["net"] for t in misfires)
    review=[]
    if len(net)<100:
        review.append(f"Only {len(net)} closed trades. Extend the time window and report uncertainty before judging trade expectancy.")
    if pnl<=0 or (pf is not None and pf<1):
        review.append(f"Reject this configuration. Marked P&L is {pnl:,.2f} USDT and closed trades earned {net.sum():,.2f} USDT.")
    elif len(net)>=100:
        review.append(f"Positive historical P&L of {pnl:,.2f} USDT merits forward validation. The seven-day block bootstrap produced positive mean daily returns in {positive:.1f}% of resamples.")
    if metrics["Path"]["Max drawdown %"] < -30:
        review.append(f"Peak-to-trough loss reached {metrics['Path']['Max drawdown %']:.1f}%. Replay smaller allocations on identical signals and measure both drawdown and return. Smaller size alone cannot repair negative trade expectancy.")
    if fees>0 and pnl<0:
        review.append(f"Fees alone consumed {fees:,.2f} USDT. Measure the expected move at entry against round-trip fees and slippage. Freeze one minimum-move filter, then replay at base and double costs.")
    if payoff and win is not None:
        review.append(f"At the observed payoff of {payoff:.2f}, break-even requires {100/(1+payoff):.1f}% wins excluding scratches. The sample delivered {100*len(wins)/(len(wins)+len(losses)):.1f}%. Test an exit change separately from an entry change.")
    if not rs:
        review.append("Initial risk is missing. Record the stop and target at entry, then compare realized R, loss overruns and target attainment.")
    review.append(critique_entries(records,curve.index[len(curve)*2//3]))
    review.append("Freeze the proposed rule before testing it on a new six-month period. Compare net expectancy, profit factor, drawdown and trade count against the unchanged baseline.")
    if hasattr(strategy,"description"):
        review.append(strategy.description)
    return dict(**journal_provenance(), strategy=getattr(strategy,"name",type(strategy).__name__),metrics=metrics,trades=records,
                review=review,first=str(curve.index[0]),last=str(curve.index[-1]),bars=len(curve),
                capital=result.initial_cash,daily=json.loads(daily.rename_axis("date").reset_index().to_json(orient="records",date_format="iso")),
                intraday=np.round(curve.equity.to_numpy(),6).tolist(),step=(curve.index[1]-curve.index[0]).total_seconds())


def render_journal(runs):
    """runs contains (symbol, BacktestResult) pairs, one independent portfolio each."""
    from plotly.offline import get_plotlyjs
    runs=list(runs)
    if not runs or any(r.journal is None for _,r in runs):
        raise ValueError("A journal requires full research runs")
    payload = [{"engine_version": "unavailable", "git_sha": "unavailable", **r.journal, "symbol": s}
               for s, r in runs]
    payload = [with_cost_stress(run) for run in payload]
    data=json.dumps(payload,default=lambda x:x.item(),allow_nan=False).replace("<","\\u003c")
    template=Path(__file__).with_name("journal.html").read_text(encoding="utf-8")
    return template.replace("/*DATA*/",data).replace("/*PLOTLY*/",get_plotlyjs())


def write_journal(path, runs):
    Path(path).write_text(render_journal(runs),encoding="utf-8")
