"""Incremental structure detector. Call once per closed execution bar."""
from collections import deque
from dataclasses import dataclass
import math

@dataclass
class Level:
    kind: str
    price: float
    born: int
    touches: int = 0
    stacked: int = 1
    fractal: int = 0
    def score(self, now):
        return (self.stacked + math.log1p(self.touches)) / (1 + (now-self.born)/288)

class Structure:
    def __init__(self):
        self.bars = deque(maxlen=11)
        self.levels = {}
        self.periods = {}
        self.i = 0
        self.pivots = {}

    def update(self, ts, high, low, atr):
        self.i += 1
        for key, level in list(self.levels.items()):
            if low <= level.price <= high:
                level.touches += 1
            if (level.kind == "bull_fvg" and low <= level.price or
                level.kind == "bear_fvg" and high >= level.price or
                level.kind.startswith("swing") and self.i-level.born > 2016):
                del self.levels[key]
        if len(self.bars) >= 2:
            _, oldhigh, oldlow = self.bars[-2]
            if low > oldhigh:
                self.levels["bull_fvg",self.i] = Level("bull_fvg",oldhigh,self.i)
            if high < oldlow:
                self.levels["bear_fvg",self.i] = Level("bear_fvg",oldlow,self.i)
        self.bars.append((self.i,high,low))
        for n in (3,5):
            if len(self.bars) < 2*n+1:
                continue
            window = list(self.bars)[-2*n-1:]
            born, h, l = window[n]
            for kind, price, col, fn in (("swing_high",h,1,max),("swing_low",l,2,min)):
                others = [r[col] for j,r in enumerate(window) if j != n]
                if price != fn([price,*others]) or price in others:
                    continue
                if n == 5:
                    prior = self.pivots.get((kind,born))
                    if prior is not None:
                        prior.fractal = 5
                    continue
                near = [v for v in self.levels.values() if v.kind==kind and abs(v.price-price)<=0.15*atr]
                if near:
                    level = min(near,key=lambda v:abs(v.price-price))
                    level.price = (level.price*level.stacked+price)/(level.stacked+1)
                    level.stacked += 1
                else:
                    level = Level(kind,price,born,fractal=3)
                    self.levels[kind,born] = level
                self.pivots[kind,born] = level
        self.pivots = {k:v for k,v in self.pivots.items() if self.i-k[1]<=5}
        keys = {"day":ts.date(),"week":ts.isocalendar()[:2],"month":(ts.year,ts.month)}
        for name, start, end in (("asia",0,8),("london",7,16),("new_york",13,22)):
            keys[name] = ts.date() if start <= ts.hour < end else None
        for name, key in keys.items():
            old = self.periods.get(name)
            if old and old[0] != key:
                for suffix,value in (("high",old[1]),("low",old[2])):
                    kind = name+"_"+suffix
                    if old[3]:
                        self.levels[kind] = Level(kind,value,self.i)
                del self.periods[name]
            if key is not None:
                if name in self.periods:
                    p=self.periods[name]
                    p[1],p[2]=max(p[1],high),min(p[2],low)
                else:
                    # Initial observation can be partway through a period.
                    self.periods[name]=[key,high,low,self.i>1]
        return list(self.levels.values())
