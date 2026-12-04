"""Controlled-English rules. All decisions use the completed bar and fill next open."""
import re
import numpy as np
import pandas as pd

STRUCTURE=r"(?:previous (?:hour|day|week|month|swing) (?:high|low)|last \d+ minutes? (?:high|low)|minutes (?:until day end|since day open))"
FVG_SEQUENCE="previous day low setup followed by gap breakout"
PAST_PRICE=r"(?:previous|two bars ago) (?:open|high|low|close)"
CHANNEL=r"donchian (?:upper|lower|midpoint) [1-9]\d{0,3}"
OPERAND=rf"(?:{CHANNEL}|{FVG_SEQUENCE}|{STRUCTURE}|{PAST_PRICE}|close|open|high|low|volume|vwap|(?:sma|ema|rsi)\s*\(?\s*\d+\s*\)?|\d+(?:\.\d+)?)"
CONDITION=re.compile(rf"({OPERAND})\s+(crosses above|crosses below|is above|is below|above|below|<=|>=|>|<)\s+({OPERAND})",re.I)


from collections import namedtuple
Scored = namedtuple("Scored", "threshold groups")

def conditions(text):
    text=re.sub(r"^(?:buy|enter(?: long)?|sell|exit)\s+(?:when|if)\s+","",text.strip().lower())
    text=re.sub(r"\b(?:the )?closing price\b","close",text)
    if text.startswith("score "):
        header = re.fullmatch(r"score >= ([1-9]\d*) from (.+)", text)
        if not header:
            raise ValueError("Use score >= 3 from 1 x condition plus 2 x condition.")
        groups = []
        for term in header[2].split(" plus "):
            item = re.fullmatch(r"([1-9]\d*) x (.+)", term)
            if not item or "score " in item[2]:
                raise ValueError("Specify a positive weight for each condition.")
            groups.append((int(item[1]), conditions(item[2])))
        if int(header[1]) > sum(weight for weight, _ in groups):
            raise ValueError("Score exceeds available points.")
        return Scored(int(header[1]), groups)
    clauses=re.split(r"\s+and\s+",text.rstrip("."))
    parsed=[]
    for clause in clauses:
        match=CONDITION.fullmatch(clause.strip())
        if not match:
            raise ValueError(f"Cannot interpret “{clause}”. Use a supported condition or join conditions with AND.")
        parsed.append(match.groups())
    return parsed


def interval(bars):
    steps=bars.timestamp.diff().dropna()
    if steps.empty or steps.nunique()!=1 or steps.iloc[0]<=pd.Timedelta(0):
        raise ValueError("Market structure requires regularly spaced candles.")
    return steps.iloc[0]


def timeframe_bars(bars,minutes):
    from .ohlcv import validate_ohlcv
    bars=validate_ohlcv(bars)
    if minutes is None:
        return bars
    step=interval(bars)
    aim=pd.Timedelta(minutes=minutes)
    if aim<step or aim%step or pd.Timedelta(days=1)%aim:
        raise ValueError(f"Cannot build {minutes}-minute candles from {step} data. Upload aligned, finer candles.")
    if (bars.timestamp.dt.floor(step)!=bars.timestamp).any():
        raise ValueError("Candle opens must align to the UTC timeframe grid.")
    if aim==step:
        return bars
    groups=bars.set_index("timestamp").resample(aim)
    result=groups.agg(dict(open="first",high="max",low="min",close="last",volume="sum"))
    return result.loc[groups.size()==aim//step].reset_index()


def reversal_levels(bars,key):
    from .structure_brief import swings, structural_break
    highs,lows,closes=(bars[col].to_numpy() for col in ("high","low","close"))
    hi,lo=[],[]
    values=np.full(len(bars),np.nan)
    side=1 if key=="low" else -1
    last_break=None
    latest=np.nan
    for i in range(len(bars)):
        for series,points,is_high in ((highs,hi,True),(lows,lo,False)):
            if swings(series,i,is_high):
                points.append((i-2,series[i-2]))
        broken=structural_break(side,hi,lo,i,closes,allow_line=False)
        if broken is not None:
            pivot=(hi if side==1 else lo)[-1][0]
            if pivot!=last_break:
                latest=lows[pivot+1:i+1].min() if side==1 else highs[pivot+1:i+1].max()
                last_break=pivot
        values[i]=latest
    return pd.Series(values,index=bars.index)


def day_low_then_gap_break(bars,side=1):
    previous=side*operand("previous day low" if side==1 else "previous day high",bars).to_numpy()
    highs,lows,closes=(bars[col].to_numpy() for col in ("high","low","close"))
    if side==-1:
        highs,lows,closes=-lows,-highs,-closes
    days=bars.timestamp.dt.floor("D").to_numpy()
    signal=np.zeros(len(bars),dtype=bool)
    armed=False
    upper=np.nan
    for i,close in enumerate(closes):
        if i==0 or days[i]!=days[i-1]:
            armed=False
        if close>upper:
            signal[i]=armed and close>previous[i]
            armed=armed and not signal[i]
            upper=np.nan
        if close<previous[i]:
            armed=True
        if i>=2 and highs[i]<lows[i-2]:
            upper=lows[i-2]
    return pd.Series(signal.astype(int),index=bars.index)


def operand(token,bars):
    if re.fullmatch(CHANNEL, token):
        _, band, period = token.split()
        high = bars.high.shift().rolling(int(period)).max()
        low = bars.low.shift().rolling(int(period)).min()
        return high if band == "upper" else low if band == "lower" else (high + low) / 2
    if token==FVG_SEQUENCE:
        return day_low_then_gap_break(bars)
    if token.startswith("previous swing "):
        return reversal_levels(bars,token.split()[-1])
    if re.fullmatch(PAST_PRICE,token):
        return bars[token.split()[-1]].shift(1 if token.startswith("previous") else 2)
    if re.fullmatch(STRUCTURE,token):
        step=interval(bars)
        stamp=bars.timestamp
        day=stamp.dt.floor("D")
        if token.startswith("minutes "):
            elapsed=(stamp+step-day).dt.total_seconds()/60
            return 1440-elapsed if "until" in token else elapsed
        if token.startswith("last "):
            span=pd.Timedelta(minutes=int(token.split()[1]))
            if span<=pd.Timedelta(0) or span%step:
                raise ValueError("The lookback must be a positive whole number of decision candles.")
            key=token.split()[-1]
            return bars[key].shift().rolling(span//step).agg("max" if key=="high" else "min")
        _,period,key=token.split()
        if period=="month":
            if pd.Timedelta(days=1)%step or (stamp.dt.floor(step)!=stamp).any():
                raise ValueError("Previous month levels require UTC-aligned candles dividing a day.")
            start=day-pd.to_timedelta(day.dt.day-1,unit="D")
            groups=bars.groupby(start)[key]
            levels=groups.agg("max" if key=="high" else "min")
            span=pd.to_timedelta(levels.index.days_in_month,unit="D")
            complete=levels.where(groups.size()*step==span)
            return (start-pd.offsets.MonthBegin(1)).map(complete)
        start=day if period=="day" else day-pd.to_timedelta(day.dt.weekday,unit="D")
        span=pd.Timedelta(days=1 if period=="day" else 7)
        if period=="hour":
            start=stamp.dt.floor("h")
            span=pd.Timedelta(hours=1)
        if span%step or (stamp.dt.floor(step)!=stamp).any():
            raise ValueError(f"Previous {period} levels require aligned candles dividing the period.")
        groups=bars.groupby(start)[key]
        levels=groups.agg("max" if key=="high" else "min").where(groups.size()*step==span)
        return (start-span).map(levels)
    if token in ("open","high","low","close","volume"):
        return bars[token]
    if token=="vwap":
        day=bars.timestamp.dt.floor("D")
        value=bars.volume*(bars.high+bars.low+bars.close)/3
        return value.groupby(day).cumsum()/bars.volume.groupby(day).cumsum().replace(0,np.nan)
    m=re.fullmatch(r"(sma|ema|rsi)\s*\(?\s*(\d+)\s*\)?",token)
    if not m:
        return pd.Series(float(token),index=bars.index)
    name,n=m[1],int(m[2])
    if not 2<=n<=10000:
        raise ValueError("Indicator periods must be between 2 and 10000 bars.")
    if name=="sma":
        return bars.close.rolling(n).mean()
    if name=="ema":
        return bars.close.ewm(span=n,adjust=False,min_periods=n).mean()
    change=bars.close.diff()
    up=change.clip(lower=0).rolling(n).mean()
    down=(-change.clip(upper=0)).rolling(n).mean()
    return 100*up/(up+down).replace(0,np.nan)


def evaluate(parsed,bars):
    if isinstance(parsed, Scored):
        points = sum(weight * evaluate(group, bars).astype(int) for weight, group in parsed.groups)
        return points >= parsed.threshold
    result=pd.Series(True,index=bars.index)
    for left,op,right in parsed:
        a,b=operand(left,bars),operand(right,bars)
        above="above" in op or op in (">",">=")
        condition=a.gt(b) if above else a.lt(b)
        if op in ("<=",">="):
            condition |= a.eq(b)
        if op.startswith("crosses"):
            condition &= a.shift().le(b.shift()) if above else a.shift().ge(b.shift())
        result &= condition
    return result


class DescribedStrategy:
    def __init__(self,name,entry,exit_rule,stop_pct,target_pct,trail_pct=0,*,range_stop=None,target_r=None,trail_r=None,hour_exit=False,entry_hour_low=False,stop_buffer_pct=0.):
        self.name=name
        self.entry=conditions(entry)
        self.exit=conditions(exit_rule) if exit_rule.strip() else None
        if not (0<stop_pct<100 and np.isfinite(target_pct) and target_pct>=0 and 0<=trail_pct<100):
            raise ValueError("Invalid stop, target or trailing percentage.")
        self.stop=stop_pct/100
        self.target=target_pct/100
        self.trail=trail_pct/100
        self.hour_exit=hour_exit
        self.entry_hour_low=entry_hour_low
        self.range_stop=range_stop
        self.stop_buffer_pct=stop_buffer_pct
        self.target_r=target_r
        self.trail_r=trail_r
        self.description=(f"Enter long when {entry}. Additional exit: {exit_rule or 'none'}. "
                          f"Stop {stop_pct:g}%, target {target_pct:g}%, trailing {trail_pct:g}% "
                          "(0 disables). All triggers use completed closes and fill at the next open.")
        if range_stop is not None or target_r is not None or trail_r is not None:
            self.description=(f"Enter on {entry}; exit on {exit_rule or 'risk rules'}. Stop: "
                              f"{range_stop or str(stop_pct)+'%'}. Target: {str(target_r)+'R' if target_r else str(target_pct)+'%'}. "
                              f"Trail: {str(trail_r)+'R' if trail_r else str(trail_pct)+'%'}. Decisions at close, fills next open.")

        if self.entry_hour_low:
            self.description += " The observed hour low through the signal close overrides the percentage stop and stays fixed."
        if stop_buffer_pct:
            self.description += f" The fixed stop is {stop_buffer_pct:g}% below the previous {range_stop[0]} {'high' if range_stop[1] else 'low'}."
        if self.hour_exit:
            self.description += " Flatten at the last bar open before the UTC hour ends."
        if not self.target:
            self.description += " No profit target."

    def entry_plan(self,previous,price):
        stop=self.stop_levels.get(previous.name) if self.range_stop or self.entry_hour_low else price*(1-self.stop)
        return dict(stop=stop,target=price+self.target_r*(price-stop) if self.target_r else price*(1+self.target) if self.target else None)

    def accepts_entry(self,signal_time,price):
        return not (self.range_stop or self.entry_hour_low) or self.stop_levels.get(signal_time,np.nan)<price

    def prepare_decisions(self,bars):
        entries=evaluate(self.entry,bars)
        if self.range_stop:
            period,fraction=self.range_stop
            if fraction in (0,1):
                level=operand(f"previous {period} {'high' if fraction else 'low'}",bars)
            else:
                low=operand(f"previous {period} low",bars)
                level=low+fraction*(operand(f"previous {period} high",bars)-low)
            level=level*(1-self.stop_buffer_pct/100)
            self.stop_levels=dict(zip(bars.timestamp,level))
            entries &= level.lt(bars.close)
        last_open=pd.Series(False,index=bars.index)
        if self.hour_exit or self.entry_hour_low:
            step=interval(bars)
            hour=pd.Timedelta(hours=1)
            stamp=bars.timestamp
            if step>=hour or hour%step or (stamp.dt.floor(step)!=stamp).any():
                raise ValueError("Choose aligned sub-hour candles for intrahour entry or exit rules.")
            bucket=stamp.dt.floor("h")
            same_hour=(stamp+step).dt.floor("h").eq(bucket)
            if self.entry_hour_low:
                level=bars.low.groupby(bucket).cummin().where(bucket>=stamp.iloc[0])
                self.stop_levels=dict(zip(stamp,level))
                entries &= same_hour & level.lt(bars.close)
            if self.hour_exit:
                last_open=(stamp+2*step).dt.floor("h").ne(bucket)
                entries &= ~last_open
        exits=evaluate(self.exit,bars) if self.exit else pd.Series(False,index=bars.index)
        exits |= last_open
        held = desired = False
        peak = initial_stop = 0.

        def decide(i, quantity, entry):
            nonlocal held, desired, peak, initial_stop
            close = bars.close.iat[i]
            if quantity:
                if not held:
                    peak = entry
                    if self.range_stop or self.entry_hour_low:
                        initial_stop = self.stop_levels[bars.timestamp.iat[i-1]]
                if not (self.range_stop or self.entry_hour_low):
                    initial_stop = entry*(1-self.stop)
                risk = entry-initial_stop
                target = entry+self.target_r*risk if self.target_r else entry*(1+self.target)
                peak=max(peak,close)
                stop=initial_stop
                if self.trail_r:
                    stop=max(stop,peak-self.trail_r*risk)
                elif self.trail:
                    stop=max(stop,peak*(1-self.trail))
                desired=desired and not (close<=stop or ((self.target or self.target_r) and close>=target) or exits.iloc[i])
            else:
                desired=bool(entries.iloc[i])
            held = quantity > 0
            return int(desired)
        return decide

    slippage_rate = 0.

    def generate_signals(self, bars):
        from .execution import ExecutionConfig
        costs = ExecutionConfig.legacy(0., self.slippage_rate)
        decide = self.prepare_decisions(bars)
        targets = []
        desired = held = 0
        entry = 0.
        for i, opening in enumerate(bars.open):
            if desired and not held:
                entry = costs.price(opening, 1, 1., "taker", None)
                if self.range_stop or self.entry_hour_low:
                    desired = self.accepts_entry(bars.timestamp.iat[i-1], entry)
            held = desired
            desired = decide(i, held, entry)
            targets.append(desired)
        return pd.Series(targets, index=bars.index)
