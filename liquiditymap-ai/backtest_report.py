"""Journal statistics and a self-contained interactive HTML report."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import linregress, norm, skew, kurtosis
from plotly.offline import get_plotlyjs
from backtest import CFG,OUT

def ratio(x,y):
    return x/y if np.isfinite(y) and y!=0 else np.nan

def streak(series):
    return max((len(g) for yes,g in series.groupby(series.ne(series.shift()).cumsum()) if g.iloc[0]),default=0)

def stats(t, days):
    p=t.net
    win=p[p>0]; loss=p[p<0]
    path=np.r_[CFG["capital_usdt"],t.equity]
    peaks=np.maximum.accumulate(path)
    dd=path-peaks
    daily=p.groupby(t.exit_time.dt.floor("D")).sum().reindex(days,fill_value=0)
    returns=daily/(CFG["capital_usdt"]+daily.cumsum().shift(fill_value=0))
    sr=ratio(returns.mean(),returns.std())
    payoff=ratio(win.mean(),-loss.mean())
    wr=ratio(len(win),len(win)+len(loss))
    fit=linregress(np.arange(len(path)),path) if len(path)>2 else None
    winners=t[p>0]; losers=t[p<0]
    return {"Net P&L":p.sum(),"Gross P&L":t.gross.sum(),"Fees paid":t.fees.sum(),"Slippage":t.slippage.sum(),
            "Funding paid":t.funding.sum(),"Turnover USDT":t.volume_usdt.sum(),"Trades":len(t),"Wins":len(win),
            "Losses":len(loss),"Scratches":len(t)-len(win)-len(loss),"Win %":100*ratio(len(win),len(t)),
            "Win % excluding scratches":100*wr,"Expectancy per trade":p.mean(),"Average win":win.mean(),
            "Average loss":loss.mean(),"Largest win":win.max(),"Largest loss":loss.min(),
            "Profit factor":ratio(win.sum(),-loss.sum()),"Win/loss size ratio":payoff,
            "Kelly %":100*(wr-ratio(1-wr,payoff)),"Trade P&L SD":p.std(),"SQN (R)":np.sqrt(len(t))*ratio(t.R.mean(),t.R.std()),
            "Daily Sharpe annualized":sr*np.sqrt(365),"Daily Sortino annualized":np.sqrt(365)*ratio(returns.mean(),np.sqrt(np.mean(np.minimum(returns,0)**2))),
            "Equity slope t-stat (K-ratio variant)":ratio(fit.slope,fit.stderr) if fit else np.nan,
            "Max drawdown USDT":dd.min(),"Max drawdown %":100*np.min(dd/peaks),"Recovery factor":ratio(p.sum(),-dd.min()),
            "Profitable active days %":100*ratio((daily>0).sum(),t.exit_time.dt.date.nunique()),
            "Max winning streak":streak(p>0),"Max losing streak":streak(p<0),"Average hold min":t.hold.mean(),
            "Winning hold min":winners.hold.mean(),"Losing hold min":losers.hold.mean(),"Long P&L":t.loc[t.direction.eq("long"),"net"].sum(),
            "Short P&L":t.loc[t.direction.eq("short"),"net"].sum(),"R coverage %":100*t.R.notna().mean(),
            "Expectancy R":t.R.mean(),"Avg winning R":winners.R.mean(),"Avg losing R":losers.R.mean(),
            "Losing trades within 1R % (after costs)":100*losers.R.ge(-1).mean(),"Average planned R":t.planned_R.mean(),
            "Target hit %":100*t.reason.eq("target").mean(),"Avg MFE":t.mfe.mean(),"Avg MAE":t.mae.mean(),
            "MFE / MAE":ratio(t.mfe.mean(),t.mae.mean()),"Avg gross capture % (MFE > 0)":100*(t.gross/t.mfe.where(t.mfe>0)).mean(),
            "Avg MFE on losers":losers.mfe.mean(),"Avg MAE on winners":winners.mae.mean(),"Avg MAE on losers":losers.mae.mean()}

def bootstrap(daily):
    # Resample paired consecutive two-day blocks with wraparound.
    v=np.asarray(daily); rng=np.random.default_rng(511)
    starts=rng.integers(0,len(v),(4000,(len(v)+1)//2))
    samples=v[(starts[:,:,None]+np.arange(2))%len(v)].reshape(4000,-1)[:,:len(v)].sum(axis=1)
    return np.quantile(samples,[.025,.975]).tolist(),float(np.mean(samples>0))

def publish(trades,scores,counts,start,end):
    trades=trades.sort_values(["method","setup","cost","exit_time"])
    assert (trades.entry_time>=trades.confirmed).all() and (trades.entry_time>=trades.signal).all()
    assert np.isfinite(trades.net).all() and np.allclose(trades.net,trades.gross-trades.fees-trades.slippage-trades.funding)
    last=max(end,trades.exit_time.max())
    days=pd.date_range(start.floor("D"),last.floor("D"),freq="D")
    metrics=[]; daily={}
    for run in counts.itertuples():
        key=(run.method,run.setup,run.cost)
        t=trades[(trades.method==run.method)&(trades.setup==run.setup)&(trades.cost==run.cost)]
        assert (t.entry_time.iloc[1:].to_numpy()>=t.exit_time.iloc[:-1].to_numpy()).all()
        assert np.allclose(CFG["capital_usdt"]+t.net.cumsum(),t.equity)
        m=stats(t,days)
        series=t.groupby(t.exit_time.dt.floor("D")).net.sum().reindex(days,fill_value=0.)
        daily[key]=series
        ci,pos=bootstrap(series)
        metrics.append(dict(method=run.method,setup=run.setup,cost=run.cost,decisions=run.decisions,**m,
                            bootstrap_positive_net_pct=100*pos,net_interval_low=ci[0],net_interval_high=ci[1]))
    summary=pd.DataFrame(metrics)
    sharpe_estimates=summary[summary.cost==1]["Daily Sharpe annualized"].dropna()/np.sqrt(365)
    trials=len(sharpe_estimates)
    if trials>1:
        expected=sharpe_estimates.std()*((1-.5772157)*norm.ppf(1-1/trials)+.5772157*norm.ppf(1-1/(trials*np.e)))
        for i,row in summary.iterrows():
            v=daily[row.method,row.setup,row.cost]
            ret=v/(CFG["capital_usdt"]+v.cumsum().shift(fill_value=0))
            sr=ratio(ret.mean(),ret.std())
            if np.isfinite(sr):
                denom=1-skew(ret)*sr+(kurtosis(ret,fisher=False)-1)*sr**2/4
                if denom>0:
                    summary.loc[i,"Deflated Sharpe probability %"]=100*norm.cdf((sr-expected)*np.sqrt(len(v)-1)/np.sqrt(denom))
    comparisons=[]
    for setup in CFG["setups"]:
        for method in ["original","adjusted"]:
            d=daily[method,setup,1]-daily["distance",setup,1]
            ci,pos=bootstrap(d)
            comparisons.append(dict(setup=setup,method=method,incremental_net=d.sum(),lower95=ci[0],upper95=ci[1],positive_bootstrap_share=pos))
    comp=pd.DataFrame(comparisons)
    trades.to_csv(OUT/"trades.csv",index=False)
    summary.to_csv(OUT/"summary.csv",index=False)
    comp.to_csv(OUT/"paired_comparison.csv",index=False)
    scores.to_csv(OUT/"probability_scores.csv",index=False)
    render_journal(trades,summary,comp,scores)
    print(summary[["method","setup","cost","Trades","Net P&L","Profit factor","Max drawdown USDT"]].to_string(index=False))
    print(comp.to_string(index=False))
    print(scores.groupby(["outcome","method"]).apply(lambda g:np.average(g.brier,weights=g.n),include_groups=False))

def refresh_journal():
    def saved(name):
        path=OUT/name
        return pd.read_csv(path) if path.exists() else pd.DataFrame()
    render_journal(*(saved(n) for n in ["trades.csv","summary.csv","paired_comparison.csv","probability_scores.csv"]))

def render_journal(trades,summary,comp,scores):
    template=Path("journal_template.html").read_text(encoding="utf-8")
    template=template.replace("/*SQUEEZES*/",(OUT/"squeeze_report.json").read_text())
    edge_path=OUT/"edge/report.json"
    template=template.replace("/*EDGE*/",edge_path.read_text() if edge_path.exists() else "null")
    if len(trades):
        trades=trades.copy()
        for col in ["signal","entry_time","exit_time","confirmed","sweep_time"]:
            trades[col]=pd.to_datetime(trades[col],utc=True)
    records=lambda d:d.to_json(orient="records",date_format="iso",double_precision=8)
    html=template.replace("/*PLOTLY*/",get_plotlyjs()).replace("/*DATA*/",records(trades)).replace("/*STATS*/",records(summary)).replace("/*COMPARE*/",records(comp)).replace("/*SCORES*/",records(scores))
    (OUT/"journal.html").write_text(html,encoding="utf-8")
