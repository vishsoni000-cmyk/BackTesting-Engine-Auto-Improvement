"""Deribit inverse BTC/ETH options. OI is in base-currency units."""
import numpy as np
import pandas as pd
from scipy.optimize import brentq


def summarize(chain):
    spot = float(chain.spot.median())
    now = chain.available_at.max()
    c = chain.loc[(chain.expiry > now) & chain.oi.gt(0)].copy()
    if c.empty:
        return {}
    c["sign"] = np.where(c.kind.eq("call"),1.,-1.)
    c["gex"] = c.sign*c.oi*c.gamma*spot**2*0.01
    table = c.pivot_table(index="strike",columns="kind",values="oi",aggfunc="sum",fill_value=0).reindex(columns=["call","put"],fill_value=0)
    table["gex"] = c.groupby("strike").gex.sum()
    table["oi"] = table.call+table.put
    strikes = table.index.to_numpy()
    pain = [np.dot(np.maximum(s-strikes,0),table.call)+np.dot(np.maximum(strikes-s,0),table.put) for s in strikes]
    # Reprice gamma across spot with fixed IV and time, zero rates and unit multiplier.
    valid = c.loc[c.iv.gt(0)]
    voltime = valid.iv.to_numpy()/100 * np.sqrt((valid.expiry.to_numpy()-now)/(365.25*86400000))
    k = valid.strike.to_numpy()
    weight = (valid.sign*valid.oi).to_numpy()
    def exposure(s):
        d1 = np.log(s/k)/voltime+voltime/2
        return np.sum(weight*np.exp(-d1*d1/2)*s/voltime)*0.01/np.sqrt(2*np.pi)
    grid = np.linspace(0.7*spot,1.3*spot,121)
    vals = [exposure(s) for s in grid]
    roots = [brentq(exposure,a,b) for a,b,x,y in zip(grid,grid[1:],vals,vals[1:]) if x*y<0]
    return dict(walls=table.nlargest(3,"oi").index.tolist(),flip=min(roots,key=lambda x:abs(x-spot),default=np.nan),
                max_pain=float(strikes[np.argmin(pain)]),regime=int(np.sign(table.gex.sum())),by_strike=table)
