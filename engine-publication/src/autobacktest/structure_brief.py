"""Confirmed structural-break, imbalance and retest replay on OHLCV bars."""
import re
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .engine import BacktestResult
from .journal import check_sample, summarize
from .rule_strategy import timeframe_bars, operand


def split_brief(text):
    """Remove a headed glossary only when an explicit trading section follows."""
    lines=text.replace("\\","").strip()
    parts=re.split(r"(?im)^\s*(?:#{1,4}\s*)?entry conditions\s*:?\s*$",lines,maxsplit=1)
    if len(parts)==2 and re.search(r"(?i)core setup components|concept definitions|glossary",parts[0]):
        return parts[0].strip(),parts[1].strip()
    return "",lines


def matches_structure(text):
    _,rules=split_brief(text)
    return all(re.search(p,rules,re.I) for p in
               (r"\bfvg\b|fair value gap",r"\bchoch\b|change of character",r"retest",r"limit order|limit entry"))


def unmatched_instructions(rules):
    """Surface clauses outside this template; users can still test a disclosed subset."""
    vocabulary=(r"choch|character|break|imbalance|gap|fvg|retest|confluence|midpoint|"
                r"stop|invalidation|target|profit|fibonacci|elliott|wave|risk|bos|trail|"
                r"session|market|liquidity|swing|entry|order|position|structur")
    other=(r"\b(?:rsi|sma|ema|vwap|macd|adx|atr|volume|funding|open interest|news|"
           r"only long|only short|long only|short only)\b|\d+\s*(?:% risk|minute|hour|bps)")
    clauses=re.split(r"\n|;|(?<=[.!?])\s+",rules)
    return [line.strip() for line in clauses if re.search(r"\w",line) and
            (not re.search(vocabulary,line,re.I) or re.search(other,line,re.I))]


@dataclass(frozen=True)
class StructureSetup:
    minutes:int=15
    expiry:int=8
    risk_pct:float=.5
    fib:float=1.618
    wave_filter:bool=False
    golden_filter:bool=False
    ny_only:bool=True
    entry_at_level:bool=False
    name:str="Structural break and FVG retest"

    @property
    def description(self):
        return (f"{self.minutes}-minute bars. Two bars on each side confirm a swing. Close through the last lower high / higher low "
                "after a two-swing trend, or through the line of the two descending highs / ascending lows. "
                "A breakout on candle two or three must leave a three-wick FVG containing the broken level. "
                f"Limit at {'the broken level' if self.entry_at_level else 'the FVG midpoint'}, valid for {self.expiry} bars. "
                f"Risk {self.risk_pct}% of equity, notional capped at equity. Stop one basis point beyond the three-bar extreme. "
                f"Half off at 1R if before the final target. Final target is the nearest favorable previous-day extreme, "
                f"{self.fib}x breakout-leg projection from entry, or wave-4 pivot on a detected impulse reversal. "
                "Fresh close through a confirmed swing after entry moves stop to entry; subsequent confirmed swings trail. "
                "Opposite structural shift exits next open. Stops first on ambiguous bars; no favorable exit on the fill bar. "
                f"NY weekday 04:00–11:00 entry window: {self.ny_only}. Five-wave pivot filter: {self.wave_filter}. "
                f"61.8% retracement inside gap required: {self.golden_filter}. Synthetic long/short on spot reference prices; financing excluded.")


def swings(values,i,high):
    if i<4:
        return False
    window=np.asarray(values[i-4:i+1])
    return window[2]==(max(window) if high else min(window)) and np.count_nonzero(window==window[2])==1


def wave_target(pivots,side):
    """Alternating six pivots, wave 2 holds origin, 4 avoids 1, wave 3 not shortest."""
    if len(pivots)<6:
        return None
    points=pivots[-6:]
    if [p[0] for p in points]!=[side,-side,side,-side,side,-side]:
        return None
    a,b,c,d,e,f=[-side*p[2] for p in points]
    if a<c<b<e<d<f and d-c>=min(b-a,f-e):
        return points[4][2]
    return None


def structural_break(side,hi,lo,i,close,allow_line=True):
    levels,other=(hi,lo) if side==1 else (lo,hi)
    if min(len(levels),len(other))<2:
        return None
    (a,x),(b,y)=levels[-2:]
    if side*(y-x)>=0:
        return None
    if side*(other[-1][1]-other[-2][1])<0 and side*(close[i-1]-y)<=0<side*(close[i]-y):
        return y
    if not allow_line:
        return None
    slope=(y-x)/(b-a)
    level=y+slope*(i-b)
    if side*(close[i-1]-(level-slope))<=0<side*(close[i]-level):
        return level
    return None


from .execution import ExecutionConfig, FILL_COLUMNS, Order, bracket_fill


def replay(data,setup=StructureSetup(),capital=10000.,fee_bps=10.,slip_bps=5., *, execution=None):
    source=timeframe_bars(data,None)
    bars=timeframe_bars(source,setup.minutes)
    # Use all observed source bars inside each completed decision candle.
    step=source.timestamp.iloc[1]-source.timestamp.iloc[0] if len(source)>1 else None
    subbars=source.set_index("timestamp").loc[:,["open","high","low","close"]]
    sub_index=subbars.index.get_indexer(bars.timestamp)
    stride=int(pd.Timedelta(minutes=setup.minutes)/step) if step else 1
    sub_values=subbars.to_numpy()
    costs = execution or ExecutionConfig.legacy(fee_bps/10000, slip_bps/10000)
    history = costs.history(source)
    volumes = source.volume.to_numpy()

    check_sample(bars.timestamp)
    if not (0<setup.risk_pct<=100 and setup.expiry>=1 and capital>0 and 0<=fee_bps<10000 and 0<=slip_bps<10000 and setup.fib>1):
        raise ValueError("Invalid execution settings")
    ts=bars.timestamp
    op,high,low,cl=(bars[k].to_numpy() for k in ("open","high","low","close"))
    daily_high=operand("previous day high",bars).to_numpy()
    daily_low=operand("previous day low",bars).to_numpy()
    local=ts.dt.tz_convert("America/New_York")
    allowed=(local.dt.weekday.lt(5)&local.dt.hour.ge(4)&local.dt.hour.lt(11)).to_numpy()
    relative_volume=bars.volume/bars.volume.shift().rolling(20).mean().replace(0,np.nan)
    hi,lo,pivots=[],[],[]
    breaks={}
    order=position=None
    balance=capital
    curve=[]; fills=[]; trades=[]
    adverse=np.full(len(bars),np.nan); favorable=adverse.copy()
    realized=np.zeros(len(bars)); closes=np.zeros(len(bars),dtype=int)
    counts=dict(breaks=0,confluent_gaps=0,orders=0,entries=0,partials=0)
    def fill(ref, q, side, liquidity):
        nonlocal capacity
        q = min(capacity, q)
        if q <= 0:
            return None
        row = costs.fill(fill_time, ref, side, q, liquidity, history[idx])
        if row:
            capacity -= q
            fills.append(row)
        return row

    def sell(i, ref, q, why):
        nonlocal balance, position, order
        p = position
        order = None
        if why not in ("partial", "target"):
            p["pending_exit"] = why
        row = fill(ref, q, -p["side"], "maker" if why in ("partial", "target") else "taker")
        if row is None:
            return
        px, q, fee = row["price"], row["quantity"], row["fee"]
        if why == "partial":
            p["partial_done"] += q
            if p["partial_done"] >= p["qty"]/2:
                p["partial"] = True
                counts["partials"] += 1
        if why != "partial":
            value = p["side"]*(px-p["entry"])*p["left"]
            p["mae"] = max(p["mae"], -value)
            p["mfe"] = max(p["mfe"], value)
            adverse[i] = min(0., value, np.nan_to_num(adverse[i]))
            favorable[i] = max(0., value, np.nan_to_num(favorable[i]))
        gain=p["side"]*(px-p["entry"])*q
        balance+=gain-fee
        realized[i]+=gain
        p["gross"]+=gain
        p["fees"]+=fee
        p["left"]-=q
        p["proceeds"]+=px*q
        if p["left"]==0:
            net=p["gross"]-p["fees"]
            t=p["i"]
            trades.append(dict(entry=p["filled_at"].isoformat(),exit=fill_time.isoformat(),buy=p["entry"],
                sell=p["proceeds"]/p["qty"],qty=p["qty"],gross=p["gross"],fees=p["fees"],net=net,
                hold=(fill_time-p["filled_at"]).total_seconds()/60,mfe=p["mfe"],mae=p["mae"],R=net/(p["risk"]*p["qty"]),
                planned_R=p["side"]*(p["target"]-p["entry"])/p["risk"],stop=p["initial"],target=p["target"],
                tag="Long" if p["side"]==1 else "Short",exit_reason=why,
                range_pct=100*(high[t-1]-low[t-1])/cl[t-1],
                volume_ratio=None if pd.isna(relative_volume.iloc[t-1]) else relative_volume.iloc[t-1]))
            closes[i]+=1
            position=None

    for i in range(len(bars)):
        if order and (i>order["until"] or (setup.ny_only and not allowed[i])):
            order=None
        for idx in range(sub_index[i],sub_index[i]+stride):
            capacity = costs.capacity(volumes[idx])
            fill_time=subbars.index[idx]
            bar_open,bar_high,bar_low,bar_close=sub_values[idx]
            if order and position:
                # Reserve the shared bar capacity for an existing protective or profit exit.
                p = position
                side = p["side"]
                extreme = bar_high if side == 1 else bar_low
                first_target = min(side*p["target"], side*p["entry"]+p["risk"])
                stop_touched = side*(bar_low if side == 1 else bar_high) <= side*p["stop"]
                if p["flatten"] or stop_touched or side*extreme > first_target:
                    order = None
            if order:
                s=order["side"]; limit=order["entry"]
                entry_fill=Order('limit',s,limit=limit).match(bar_open,bar_high,bar_low,bar_close)
                if entry_fill is not None:
                    # Size against the risk committed when submitting the resting order.
                    # A gap beyond invalidation incurs the adverse open as the stop fill.
                    px=entry_fill
                    risk=s*(limit-order["initial"])
                    if risk>0 and balance>0:
                        if "remaining" not in order:
                            order["remaining"] = min(balance*setup.risk_pct/100/risk,
                                balance/(max(limit,px)*(1+costs.fee_rate("maker"))))
                        row = fill(px, order["remaining"], s, "maker")
                        if row:
                            q, fee = row["quantity"], row["fee"]
                            order["remaining"] -= q
                            balance -= fee
                            if position is None:
                                position=dict(order,i=i,filled_at=fill_time,entry=px,risk=risk,qty=q,left=q,
                                    gross=0.,fees=fee,proceeds=0.,stop=order["initial"],partial=False,
                                    partial_done=0.,pending_exit=None,flatten=False,protected=False,mfe=0.,mae=0.)
                                counts["entries"]+=1
                            else:
                                p = position
                                p["entry"] = (p["entry"]*p["qty"]+px*q)/(p["qty"]+q)
                                p["qty"] += q
                                p["left"] += q
                                p["fees"] += fee
                            if order["remaining"] == 0:
                                order = None
            if position:
                p=position;s=p["side"];entry=p["entry"]
                first=fill_time==p["filled_at"]
                bad=bar_low if s==1 else bar_high
                good=bar_high if s==1 else bar_low
                partial=entry+s*p["risk"]
                opening_partial=(not first and not p["flatten"] and not p["pending_exit"] and not p["partial"]
                                 and s*(p["target"]-partial)>0 and s*(bar_open-partial)>0)
                if opening_partial:
                    sell(i,bar_open,p["qty"]/2-p["partial_done"],"partial")
                bracket=bracket_fill(s,p["stop"],p["target"],bar_open,bar_high,bar_low,bar_close)
                opening_target=not first and s*(bar_open-p["target"])>0
                hit=bracket and bracket[0]=="stop"
                if p["pending_exit"] or p["flatten"] or hit or opening_target:
                    why=p["pending_exit"] or ("opposing shift" if p["flatten"] else bracket[0])
                    ref=bar_open if p["pending_exit"] or p["flatten"] else bracket[1]
                    sell(i,ref,p["left"],why)
                else:
                    # On entry bar only close and adverse extreme are certain after touch.
                    good=bar_close if first else (min(good,p["target"]) if s==1 else max(good,p["target"]))
                    adverse[i]=min(0.,s*(bad-entry)*p["left"],np.nan_to_num(adverse[i]))
                    favorable[i]=max(0.,s*(good-entry)*p["left"],np.nan_to_num(favorable[i]))
                    p["mae"]=max(p["mae"],-adverse[i]);p["mfe"]=max(p["mfe"],favorable[i])
                    if not first:
                        partial=entry+s*p["risk"]
                        if not p["partial"] and s*(p["target"]-partial)>0 and s*((bar_high if s==1 else bar_low)-partial)>0:
                            sell(i,partial,p["qty"]/2-p["partial_done"],"partial")
                        if bracket and bracket[0]=="target":
                            sell(i,p["target"],p["left"],"target")
        for sign,series,levels in ((1,high,hi),(-1,low,lo)):
            if swings(series,i,sign==1):
                j=i-2;levels.append((j,series[j]))
                point=(sign,j,series[j])
                if pivots and pivots[-1][0]==sign:
                    if sign*(series[j]-pivots[-1][2])>0:
                        pivots[-1]=point
                else:
                    pivots.append(point)
        for s in (1,-1):
            level=structural_break(s,hi,lo,i,cl)
            if level is not None:
                breaks[s]=(i,level);counts["breaks"]+=1
                if position and position["side"]==-s and structural_break(s,hi,lo,i,cl,allow_line=False) is not None:
                    position["flatten"]=True
            if position and position["side"]==s:
                p=position;levels=hi if s==1 else lo
                if levels and levels[-1][0]>p["i"] and s*(cl[i]-p["entry"])>0 and s*(cl[i-1]-levels[-1][1])<=0<s*(cl[i]-levels[-1][1]):
                    p["protected"]=True
                trail=lo if s==1 else hi
                if p["protected"]:
                    candidates=[s*p["entry"],s*p["stop"]]
                    if trail and trail[-1][0]>p["i"] and s*(cl[i]-trail[-1][1])>0:
                        candidates.append(s*trail[-1][1]* (1-s*.0001))
                    p["stop"]=s*max(candidates)
            if position or order or s not in breaks or i-breaks[s][0]>1 or i<2:
                continue
            lower,upper=(high[i-2],low[i]) if s==1 else (high[i],low[i-2])
            level=breaks[s][1]
            if upper<=lower or not lower<=level<=upper:
                continue
            counts["confluent_gaps"]+=1
            entry=level if setup.entry_at_level else (lower+upper)/2
            anchor=(lo if s==1 else hi)[-1][1]
            extreme=high[i] if s==1 else low[i]
            leg=s*(extreme-anchor)
            wave=wave_target(pivots,s)
            golden=extreme-s*.618*leg
            if leg<=0 or (setup.wave_filter and wave is None) or (setup.golden_filter and not lower<=golden<=upper):
                continue
            if setup.ny_only and not allowed[i]:
                continue
            stop=(min(low[i-2:i+1]) if s==1 else max(high[i-2:i+1]))*(1-s*.0001)
            levels=[entry+s*leg*setup.fib,daily_high[i],daily_low[i]]
            if wave is not None:
                levels.append(wave)
            target=min((v for v in levels if np.isfinite(v) and s*(v-entry)>0),key=lambda v:abs(v-entry))
            order=dict(side=s,entry=entry,initial=stop,target=target,until=i+setup.expiry)
            counts["orders"]+=1
        if i==len(bars)-1 and position:
            # The final close price becomes available at the end of this source bar.
            fill_time = subbars.index[sub_index[i] + stride - 1] + step
            sell(i,cl[i],position["left"],"end of sample")
        mark=balance+(position["side"]*(cl[i]-position["entry"])*position["left"] if position else 0.)
        curve.append(mark)
    eq=pd.DataFrame({"timestamp":ts,"equity":curve})
    ledger=pd.DataFrame(fills,columns=FILL_COLUMNS)
    result=BacktestResult(eq,ledger,capital,balance,mark,100*(mark/capital-1))
    indexed=eq.set_index("timestamp")
    roll=pd.DataFrame(dict(equity=curve,realized_gross=realized,closes=closes,worst_open=adverse,best_open=favorable),index=indexed.index)
    roll["drawdown"]=indexed.equity-indexed.equity.cummax().clip(lower=capital)
    daily=roll.resample("D").agg(dict(equity="last",realized_gross="sum",closes="sum",worst_open="min",best_open="max",drawdown="min"))
    daily["change"]=daily.equity.diff().fillna(daily.equity.iloc[0]-capital)
    open_net = position["gross"]-position["fees"]+mark-balance if position else 0.
    report=summarize(result,setup,indexed,daily,trades,open_net)
    report["execution"] = costs.provenance()
    from .research import data_hash
    report["data_hash"]=data_hash(source)
    report["review"].append(f"Structural decisions every {setup.minutes} minutes. Resting orders replayed on {step} source bars, with stop first inside unresolved bars.")
    direction=report["metrics"]["Hold & direction"]
    direction.pop("Short trades (spot)")
    for label in ["Long","Short"]:
        side_trades=[t for t in trades if t["tag"]==label]
        direction[label+" trades"]=len(side_trades)
        direction[label+" closed P&L"]=sum(t["net"] for t in side_trades)
    report["metrics"]["Setup counts"]=counts
    return replace(result,journal=report)
