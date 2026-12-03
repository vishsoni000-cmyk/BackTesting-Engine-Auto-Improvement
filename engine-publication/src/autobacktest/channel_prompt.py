"""Read the five labeled clauses of a two-sided channel breakout."""
import math
import re
from dataclasses import dataclass

from .rule_strategy import operand


@dataclass(frozen=True)
class ChannelBreakout:
    lookback: int
    ema: int
    minutes: int
    stop: float
    target: float
    name = "EMA-filtered channel breakout"

    @property
    def description(self):
        return (f"{self.minutes}-minute candles. Close above the preceding {self.lookback} highs "
                f"and EMA({self.ema}) to buy. Close below the preceding lows and EMA to short. "
                f"Next-open fills. Stop {self.stop:g}% and target {self.target:g}% from fill.")

    def signals(self,bars):
        ema=operand(f"ema({self.ema})",bars)
        upper=bars.high.shift().rolling(self.lookback).max()
        lower=bars.low.shift().rolling(self.lookback).min()
        return ((bars.close.gt(upper)&bars.close.gt(ema)).astype(int)
                -(bars.close.lt(lower)&bars.close.lt(ema)).astype(int)).to_numpy()

    def directional_plan(self,i,entry,side):
        return dict(stop=entry*(1-side*self.stop/100),target=entry*(1+side*self.target/100),
                    tag="Long" if side==1 else "Short")


def read_channel(text):
    text=" ".join(text.lower().split()).replace("×","x")
    match=re.fullmatch(
        r"buy condition: the candle closes above the highest high of the previous (\d+) candles "
        r"\((\d+) days?\) and also above the (\d+) ema\.? "
        r"sell \(short\) condition: the candle closes below the lowest low of the previous \1 candles"
        r"(?: \(\2 days?\))? and also below the \3 ema\.? entry price: the open of the next candle after the signal\.? "
        r"stop loss: ([\d.]+)% from the entry price\. for a long, entry x ([\d.]+?)\. for a short, entry x ([\d.]+?)\. "
        r"target: ([\d.]+)% from the entry price\. for a long, entry x ([\d.]+?)\. for a short, entry x ([\d.]+?)\. "
        r"the reward is twice the risk \(1:2\)\.?",text)
    if not match:
        raise ValueError("Check the channel lengths, EMA periods, entry timing and risk formulas in the five labeled clauses.")
    n,days,ema=map(int,match.groups()[:3])
    stop,ls,ss,target,lt,st=map(float,match.groups()[3:])
    if not n or not days or days*1440%n or not 2<=ema<=10000 or not 0<stop<target<100 or not all(
        math.isclose(a,b) for a,b in zip((ls,ss,lt,st,target),(1-stop/100,1+stop/100,1+target/100,1-target/100,2*stop))):
        raise ValueError("The candle duration, stop, target, multipliers and reward/risk ratio must agree.")
    return ChannelBreakout(n,ema,days*1440//n,stop,target)
