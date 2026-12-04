"""Chronological strategy research with an offline, interpretable performance critic."""
import argparse
import json
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

from backtest import CFG, portfolio
from edge_experiment import before, summary

ROOT = Path("data/edge_history")
OUT = Path("results/strategy_lab")
STEP = pd.Timedelta(minutes=5)
FEATURES = ["range_atr", "volume_ratio", "atr_percent", "directional_trend_atr"]
DESCRIPTIONS = {
    "ema_cross": "Enter on a crossover of the 8- and 24-bar exponential averages.",
    "channel_breakout": "Enter on the first close outside the prior 20-bar high or low.",
    "band_reentry": "Fade a close back inside the 20-bar, two-standard-deviation band."
}


def signals(b):
    """Rows use open-time indices. Every feature is available at the 15m close."""
    g = b.resample("15min")
    k = g.agg(dict(open="first", high="max", low="min", close="last", volume="sum"))
    k = k.where(g.close.count().eq(3), axis=0)
    c = k.close
    prev = c.shift()
    tr = pd.concat([k.high-k.low, (k.high-prev).abs(), (k.low-prev).abs()], axis=1).max(axis=1)
    k["atr"] = tr.rolling(14).mean()
    fast = c.ewm(span=8, adjust=False).mean()
    slow = c.ewm(span=24, adjust=False).mean()
    k["trend"] = (fast-slow)/k.atr
    k["range_atr"] = (k.high-k.low)/k.atr
    k["volume_ratio"] = k.volume/k.volume.shift().rolling(20).mean()
    k["atr_percent"] = 100*k.atr/c
    mean = c.rolling(20).mean()
    width = 2*c.rolling(20).std(ddof=0)
    upper = c > k.high.shift().rolling(20).max()
    lower = c < k.low.shift().rolling(20).min()
    above = c > mean+width
    below = c < mean-width
    def sides(long, short):
        return long.astype(int)-short.astype(int)
    k["ema_cross"] = sides((fast>slow)&(fast.shift()<=slow.shift()), (fast<slow)&(fast.shift()>=slow.shift()))
    k["channel_breakout"] = sides(upper & ~upper.shift(fill_value=False), lower & ~lower.shift(fill_value=False))
    k["band_reentry"] = sides(below.shift(fill_value=False)&~below, above.shift(fill_value=False)&~above)
    return k.loc[c.rolling(48).count().eq(48)].replace([np.inf,-np.inf],np.nan).dropna()


def simulate(path, direction, risk, multiple):
    entry = path[0,0]
    stop, target = entry-direction*risk, entry+direction*risk*multiple
    best = worst = 0.
    for i,(op,high,low,close) in enumerate(path):
        favorable, adverse = (high,low) if direction==1 else (low,high)
        if direction*(op-stop)<=0:
            px, reason = op, "gap_stop"
        elif direction*(op-target)>=0:
            px, reason = target, "target"
        elif direction*(adverse-stop)<=0:
            px, reason = stop, "stop"
        elif direction*(favorable-target)>=0:
            px, reason = target, "target"
        else:
            best=max(best,direction*(favorable-entry))
            worst=max(worst,-direction*(adverse-entry))
            continue
        # Exit-bar extremes have unknown order. Include only the known path to the fill.
        return i,px,reason,max(best,direction*(px-entry)),max(worst,-direction*(px-entry))
    return len(path)-1,close,"time",best,worst


def prepare(cfg, bounds):
    pools = {name:[[],[],[]] for name in cfg["strategies"]}
    funding = {}
    for sym in cfg["symbols"]:
        b = pd.read_parquet(ROOT/f"{sym}.parquet").sort_index().asfreq("5min")
        if b.index[0]>bounds[0]-pd.Timedelta(hours=12) or b.index[-1]+STEP<bounds[-1]:
            raise ValueError(f"{sym} candles do not cover the configured experiment and warm-up")
        f = pd.read_parquet(ROOT/f"{sym}_funding.parquet").sort_index()
        f = f.loc[(f.index>=bounds[0]) & (f.index<bounds[-1])].copy()
        if f.empty or pd.Series([bounds[0],*f.index,bounds[-1]]).diff().max()>pd.Timedelta(hours=9):
            raise ValueError(f"Incomplete funding history for {sym}")
        f["payment"] = f.funding * b.open.reindex(f.index,method="ffill",tolerance=STEP)
        if f.payment.isna().any():
            raise ValueError(f"Missing funding price for {sym}")
        funding[sym] = f
        book = pd.read_parquet(ROOT/f"{sym}_depth.parquet").sort_index()
        candles = b[["open","high","low","close"]].to_numpy()
        features = signals(b)
        for name, splits in pools.items():
            for row in features.loc[features[name].ne(0)].itertuples():
                ts = row.Index + 3*STEP
                period = int(bounds.searchsorted(ts,side="right")-1)
                hold = cfg["max_hold_5m_bars"]
                if period not in range(3) or ts+hold*STEP>bounds[period+1]:
                    continue
                i = b.index.get_loc(ts)
                path = candles[i:i+hold]
                if not np.isfinite(path).all():
                    continue
                sign = getattr(row,name)
                risk = row.atr*cfg["stop_atr"]
                end, px, why, best, worst = simulate(path,sign,risk,cfg["target_r"])
                entry_depth, entry_band = before(book,ts,sign)
                exit_depth, exit_band = before(book,ts+end*STEP,-sign)
                splits[period].append(dict(symbol=sym, signal=ts, entry_time=ts,
                    exit_time=ts+(end+1)*STEP, entry=path[0,0], exit=px, risk_unit=risk,
                    sign=sign, setup=name, minutes=15, score=0, reason=why,
                    entry_depth=entry_depth, entry_band_bps=entry_band,
                    exit_depth=exit_depth, exit_band_bps=exit_band, mfe_unit=best, mae_unit=worst,
                    directional_trend_atr=sign*row.trend, range_atr=row.range_atr,
                    atr_percent=row.atr_percent, volume_ratio=row.volume_ratio))
    return pools,funding


def matrix(rows):
    return np.array([[r[f] for f in FEATURES] for r in rows])


def learn(trades):
    if len(trades)<80:
        return None,None,"Insufficient training fills (80 required)."
    x = matrix(trades)
    y = np.array([r["R"] for r in trades])
    model = DecisionTreeRegressor(max_depth=2,min_samples_leaf=max(20,len(y)//10),random_state=42)
    model.fit(x,y)
    leaves = model.apply(x)
    leaf = min(np.unique(leaves),key=lambda i:y[leaves==i].mean())
    mask = leaves==leaf
    if mask.all() or y[mask].mean()>=0:
        return None,None,"No losing subgroup with sufficient training support."
    tree = model.tree_
    node = 0
    sample = x[mask][0].astype(np.float32)
    conditions = []
    while node!=leaf:
        j = tree.feature[node]
        threshold = tree.threshold[node]
        left = sample[j]<=threshold
        conditions.append(f"{FEATURES[j]} {'<=' if left else '>'} {threshold:.6g}")
        node = tree.children_left[node] if left else tree.children_right[node]
    detail = (f"Skip when {' AND '.join(conditions)}. In training, {mask.sum()} fills "
              f"averaged {y[mask].mean():+.3f}R versus {y[~mask].mean():+.3f}R on {sum(~mask)} other fills.")
    return model,leaf,detail


def filtered(rows, model, leaf):
    if model is None or not rows:
        return rows
    return [r for r,i in zip(rows,model.apply(matrix(rows))) if i!=leaf]


def passes(base, candidate, minimum):
    return (candidate["trades"]>=minimum and candidate["expectancy_R"]>0
            and candidate["net_usdt"]>base["net_usdt"]
            and candidate["expectancy_R"]>(base["expectancy_R"] or 0)
            and (candidate["profit_factor"] or 0)>max(1,base["profit_factor"] or 0)
            and base["profit_factor"] is not None)


def run(config="strategy_protocol.json", output=OUT):
    cfg=json.loads(Path(config).read_text())
    bounds=pd.to_datetime([cfg[k] for k in ["train_start","validation_start","test_start","end_exclusive"]],utc=True)
    if not bounds.is_monotonic_increasing or not bounds.is_unique:
        raise ValueError("Research boundaries must increase strictly")
    if (not cfg["symbols"] or not cfg["strategies"] or set(cfg["strategies"])-DESCRIPTIONS.keys()
        or cfg["target_r"]<=0 or cfg["stop_atr"]<=0 or not isinstance(cfg["max_hold_5m_bars"],int)
        or cfg["max_hold_5m_bars"]<1 or cfg["minimum_validation_fills"]<1):
        raise ValueError("Invalid strategy or risk configuration")
    pools,funding=prepare(cfg,bounds)
    report={}
    ledger=[]
    for name,(train,val,test) in pools.items():
        training=portfolio(train,funding)
        model, leaf, rule=learn(training)
        rows={}
        def replay(label,orders,cost=1):
            trades=portfolio(orders,funding,cost)
            ledger.extend(dict(t,stage=label,strategy=name) for t in trades)
            rows[label]=summary(trades)
            return rows[label]
        baseline=replay("Validation baseline",val)
        trial=replay("Validation critic",filtered(val,model,leaf))
        adopt=model is not None and passes(baseline,trial,cfg["minimum_validation_fills"])
        selected=filtered(test,model,leaf) if adopt else test
        replay("Test baseline",test)
        replay("Test selected",selected)
        replay("Test selected double costs",selected,2)
        drag=np.mean([(t["gross"]-t["net"])/t["risk"] for t in training]) if training else None
        gross=np.mean([t["gross"]/t["risk"] for t in training]) if training else None
        report[name]=dict(rule=rule,adopted=adopt,training=summary(training),results=rows,
                          training_cost_R=drag,training_gross_R=gross)
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(ledger).to_csv(output/"trades.csv",index=False)
    (output/"study.json").write_text(json.dumps(dict(protocol=cfg,execution=CFG,strategies=report),indent=2,allow_nan=False))
    (output/"report.html").write_text(render(cfg,report),encoding="utf-8")
    print(output.resolve()/"report.html")
    return report


def render(cfg, report):
    def num(x,fmt):
        return "—" if x is None else format(x,fmt)
    sections=[]
    for name,record in report.items():
        table=""
        for stage,r in record["results"].items():
            vals=[stage,r["trades"],num(r["win_rate"],".1%"),num(r["profit_factor"],".2f"),
                  num(r["realized_payoff_R"],".2f"),num(r["expectancy_R"],"+.3f"),
                  num(r["net_usdt"],"+,.2f"),num(r["max_dd"],",.2f")]
            table+="<tr>"+"".join(f"<td>{v}</td>" for v in vals)+"</tr>"
        action="Apply the filter" if record["adopted"] else "Keep the baseline"
        sections.append(f"<section><h2>{name.replace('_',' ').title()}</h2><p>{DESCRIPTIONS[name]}</p>"
            f"<h3>Critic finding</h3><p>{escape(record['rule'])}</p><p><b>Validation decision &middot; {action}</b></p>"
            f"<p>Training averaged {num(record['training_gross_R'],'+.3f')}R before costs. Fees, slippage, impact and funding consumed {num(record['training_cost_R'],'.3f')}R per fill on average.</p>"
            "<div><table><tr><th>Replay</th><th>Fills</th><th>Win rate</th><th>Profit factor</th>"
            "<th>Win/loss in R</th><th>Mean net R</th><th>Net USDT</th><th>Drawdown USDT</th></tr>"+table+"</table></div></section>")
    return """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Strategy research and critic</title><style>body{font:16px system-ui;color:#192c3e;background:#f4f7f8;max-width:1080px;margin:36px auto;padding:0 18px}section,header{background:white;padding:22px;margin:18px 0;border:1px solid #cddadd}h2{color:#116c65}table{width:100%;border-collapse:collapse}th,td{padding:9px;text-align:right;border-bottom:1px solid #ddd}th:first-child,td:first-child{text-align:left}div{overflow:auto}p,li{line-height:1.5}</style>
<header><h1>Strategy backtesting &amp; AI critic</h1>""" + f"""<p>{', '.join(map(escape,cfg['symbols']))} perpetual futures · UTC · {cfg['target_r']:g}R target · {cfg['stop_atr']:g} ATR stop.</p>
<ol><li>Fit a shallow regression tree to net R per training fill from {cfg['train_start']} to {cfg['validation_start']} (end exclusive). Propose skipping the worst losing leaf.</li>
<li>Replay both rules from {cfg['validation_start']} to {cfg['test_start']}. Require at least {cfg['minimum_validation_fills']} filtered fills, positive expectancy, and improvements in profit factor, net profit and mean R. Retain the baseline when these checks fail.</li>
<li>Freeze each choice and replay from {cfg['test_start']} to {cfg['end_exclusive']}. Double fees, slippage and modeled impact for the stress test. Compare each row against its own strategy baseline.</li></ol>
<p>Signals use completed 15-minute candles. Market entries use the next 5-minute open. Stops take precedence on ambiguous bars. Exit times use bar ends. One position across both symbols per strategy. Each replay starts at {CFG['capital_usdt']:,} USDT. Depth impact applies where recent snapshots exist. Funding uses archived payments with candle-open price proxies.</p>
<p>Range and directional trend are in ATR units. Volume ratio compares the last bar with the preceding 20. ATR percent is measured against the closing price. Realized win/loss compares average net winning R with average absolute losing R. Drawdown uses closed trades.</p>
<a href="trades.csv">Trade ledger</a> · <a href="study.json">Protocol and results</a></header>""" + "".join(sections)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",default="strategy_protocol.json")
    parser.add_argument("--out",default=OUT,type=Path)
    args=parser.parse_args()
    run(args.config,args.out)
