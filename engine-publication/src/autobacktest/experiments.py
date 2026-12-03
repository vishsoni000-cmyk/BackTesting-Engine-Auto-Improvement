"""Controlled re-entry experiment for above/below price-level strategies."""
from dataclasses import asdict, replace

import numpy as np
import pandas as pd

from .engine import BacktestEngine
from .prompt import PromptRules
from .research import ResearchSample
from .rule_strategy import DescribedStrategy
from .validation import walk_forward_splits


def build(spec):
    return DescribedStrategy("Prompt strategy", spec.entry, spec.exit, spec.stop, spec.target,
                             spec.trail, range_stop=spec.range_stop, target_r=spec.target_r,
                             trail_r=spec.trail_r, entry_hour_low=spec.entry_hour_low,
                             hour_exit=spec.hour_exit,stop_buffer_pct=spec.stop_buffer_pct)


def evaluate_window(spec, frame, capital, fee, slip):
    result = BacktestEngine(capital, fee, slip, diagnostic=True).run(frame, build(spec))
    ledger = result.trades
    entries = ledger.loc[ledger.side=="buy"]
    exits = ledger.loc[ledger.side=="sell"]
    cost = (entries.notional+entries.fee).to_numpy()[:len(exits)]
    net = (exits.notional-exits.fee).to_numpy()-cost
    day = result.equity_curve.set_index("timestamp").equity.resample("D").last()
    daily = day.pct_change()
    daily.iloc[0] = day.iloc[0]/capital-1
    return dict(trades=len(net), profit=float(net[net>0].sum()), loss=float(-net[net<0].sum()),
                net_return=result.total_return_pct), daily


def compare_reentries(candles, spec: PromptRules, registry, capital, fee, slip):
    import re
    entry, count = re.subn(r"(?<!crosses )(?:is )?(above|below)", r"crosses \1", spec.entry, count=1)
    if not count or "crosses crosses" in entry:
        raise ValueError("This experiment requires an above/below entry threshold.")
    sample = ResearchSample(candles, registry)
    dev = sample.development()
    width = len(dev)//6
    folds = list(walk_forward_splits(dev,len(dev)-3*width,width))
    rows=[]
    returns={}
    for name, rule in [("Baseline", spec), ("Fresh crossover", replace(spec,entry=entry))]:
        for multiple in (1., 1.5, 2.):
            daily=[]
            for number,fold in enumerate(folds,1):
                metrics, path = evaluate_window(rule,fold.test,capital,fee*multiple,slip*multiple)
                config=dict(strategy=asdict(rule),capital=capital,fee=fee*multiple,slippage=slip*multiple,
                            fold=number,start=str(fold.test.timestamp.iloc[0]),end=str(fold.test.timestamp.iloc[-1]),
                            validation="chronological fixed-rule replay, flat at fold start")
                trial=sample.record_trial(config,metrics)
                rows.append(dict(rule=name, cost=multiple, fold=number, trial=trial, **metrics))
                daily.extend(path.tolist())
            if multiple==1:
                returns[name]=np.asarray(daily)
    delta=returns["Fresh crossover"]-returns["Baseline"]
    rng=np.random.default_rng(42)
    starts=rng.integers(len(delta),size=(2000,(len(delta)+6)//7))
    blocks=(starts[:,:,None]+np.arange(7))%len(delta)
    means=delta[blocks.reshape(2000,-1)[:,:len(delta)]].mean(axis=1)
    interval=100*np.quantile(means,[.025,.975])
    stressed=[row for row in rows if row["rule"]=="Fresh crossover" and row["cost"]==2.]
    gain=sum(row["profit"] for row in stressed)
    loss=sum(row["loss"] for row in stressed)
    verdict="Inconclusive"
    if gain<=loss or interval[1]<=0:
        verdict="Reject"
    return pd.DataFrame(rows), dict(verdict=verdict, delta_daily_mean_ci_pct=interval.tolist(),
                                     stressed_profit_factor=gain/loss if loss else None,
                                     holdout_accesses_this_run=0)
