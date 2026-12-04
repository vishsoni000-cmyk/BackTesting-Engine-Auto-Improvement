"""
Liquidation-map reconstruction from open interest, order flow and price.

Model
-----
Every bar, the part of the OI change NOT explained by modelled liquidations is
treated as net positioning:

    resid = dOI + wiped
    resid > 0 -> new lots opened at bar VWAP. Side is inferred (taker imbalance,
                 bar direction, funding crowding); size is spread over leverage
                 buckets.
    resid < 0 -> pro-rata closure of every surviving lot.

Each lot carries an isolated-margin liquidation price:

    long : entry * (1 - 1/L + mmr)
    short: entry * (1 + 1/L - mmr)

A lot is wiped when a bar's high/low trades through its liquidation price.
Lots are tracked in base-asset units (coins) so they are directly comparable
to exchange open interest.

Known limits (state these in the write-up): leverage mix and side are
inferred, not observed; cross-margin accounts liquidate differently; the
first `warmup` bars have unknown pre-existing positions.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

PROFILES = {
    "conservative": (0.40, 0.30, 0.20, 0.07, 0.03),
    "balanced": (0.25, 0.30, 0.25, 0.12, 0.08),
    "retail_heavy": (0.10, 0.20, 0.30, 0.25, 0.15),
}


@dataclass(frozen=True)
class LiqParams:
    leverages: tuple = (5, 10, 25, 50, 100)
    weights: tuple = PROFILES["balanced"]
    mmr: float = 0.005        # maintenance margin rate, lowest tier
    beta: float = 3.0         # sharpness of the side-inference sigmoid
    w_flow: float = 1.0       # weight: taker buy/sell imbalance in [-1, 1]
    w_ret: float = 1.0        # weight: bar return z-score (price direction)
    w_fund: float = 0.3       # weight: funding crowding (positive -> longs)
    drift_tol: float = 0.05   # rescale lots to OI if drift exceeds this
    min_lot_frac: float = 1e-7

    def with_(self, **kw) -> "LiqParams":
        return replace(self, **kw)


class LiquidationMap:
    def __init__(self, params: LiqParams | None = None, capacity: int = 50_000):
        self.p = params or LiqParams()
        self.n = 0
        self._alloc(capacity)
        self._bars_since_compact = 0

    # ---------- storage ----------
    def _alloc(self, cap: int) -> None:
        self.entry = np.zeros(cap)
        self.side = np.zeros(cap)
        self.lev = np.zeros(cap)
        self.size = np.zeros(cap)      # coins
        self.liq = np.zeros(cap)

    def _ensure(self, extra: int) -> None:
        need = self.n + extra
        cap = len(self.size)
        if need <= cap:
            return
        new_cap = max(need, cap * 2)
        for name in ("entry", "side", "lev", "size", "liq"):
            old = getattr(self, name)
            arr = np.zeros(new_cap)
            arr[: self.n] = old[: self.n]
            setattr(self, name, arr)

    def _compact(self) -> None:
        n = self.n
        total = self.size[:n].sum()
        keep = self.size[:n] > self.p.min_lot_frac * max(total, 1e-12)
        k = int(keep.sum())
        for name in ("entry", "side", "lev", "size", "liq"):
            arr = getattr(self, name)
            arr[:k] = arr[:n][keep]
        self.n = k

    # ---------- model pieces ----------
    def long_prob(self, imb: float, ret_z: float, funding: float = 0.0) -> float:
        p = self.p
        s = p.w_flow * imb + p.w_ret * np.tanh(ret_z) + p.w_fund * np.tanh(funding / 1e-4)
        return float(1.0 / (1.0 + np.exp(-p.beta * s)))

    def liq_price(self, entry: float, side: int, lev: float) -> float:
        m = self.p.mmr
        return entry * (1 - 1 / lev + m) if side > 0 else entry * (1 + 1 / lev - m)

    def _open(self, coins: float, price: float, p_long: float) -> None:
        p = self.p
        lev = np.array(p.leverages, dtype=float)
        w = np.array(p.weights, dtype=float)
        ok = lev < 1.0 / p.mmr          # leverage above 1/mmr is liquidated on entry
        lev, w = lev[ok], w[ok] / w[ok].sum()
        self._ensure(2 * len(lev))
        for side, share in ((1, p_long), (-1, 1.0 - p_long)):
            sl = slice(self.n, self.n + len(lev))
            self.entry[sl] = price
            self.side[sl] = side
            self.lev[sl] = lev
            self.size[sl] = coins * share * w
            self.liq[sl] = price * (1 - 1 / lev + p.mmr) if side > 0 else price * (1 + 1 / lev - p.mmr)
            self.n += len(lev)

    # ---------- one bar ----------
    def step(self, high, low, vwap, oi_prev, oi, imb, ret_z, funding=0.0) -> dict:
        n = self.n
        wl = ws = wl_usd = ws_usd = 0.0
        if n:
            size, side, liq = self.size[:n], self.side[:n], self.liq[:n]
            alive = size > 0
            hit_l = alive & (side > 0) & (liq >= low)
            hit_s = alive & (side < 0) & (liq <= high)
            wl, ws = size[hit_l].sum(), size[hit_s].sum()
            wl_usd, ws_usd = (size[hit_l] * liq[hit_l]).sum(), (size[hit_s] * liq[hit_s]).sum()
            size[hit_l | hit_s] = 0.0

        resid = (oi - oi_prev) + wl + ws
        p_long = self.long_prob(imb, ret_z, funding)
        if resid > 0:
            self._open(resid, vwap, p_long)
        elif resid < 0 and self.n:
            total = self.size[: self.n].sum()
            if total > 0:
                self.size[: self.n] *= max(0.0, 1.0 - (-resid) / total)

        total = self.size[: self.n].sum()
        if oi > 0 and total > 0 and abs(total / oi - 1.0) > self.p.drift_tol:
            self.size[: self.n] *= oi / total
            total = oi

        self._bars_since_compact += 1
        if self._bars_since_compact >= 288 or self.n > 0.9 * len(self.size):
            self._compact()
            self._bars_since_compact = 0

        return dict(wiped_long_coins=wl, wiped_short_coins=ws,
                    wiped_long_usd=wl_usd, wiped_short_usd=ws_usd,
                    live_coins=total, p_long=p_long)

    # ---------- run over history ----------
    def run(self, bars: pd.DataFrame, snapshot_every: int | None = None, on_bar=None):
        """
        bars: index = bar timestamp. Columns: open high low close volume
              taker_buy_base oi  [quote_volume] [funding]
        Returns (bar_stats, snapshots). bar_stats has modelled wiped notional per bar;
        snapshots is a list of (timestamp, state DataFrame) every `snapshot_every` bars,
        usable with .density(..., state=) and .clusters(..., state=).
        """
        b = bars
        vol = b["volume"].to_numpy(float)
        tb = b["taker_buy_base"].to_numpy(float)
        imb = np.where(vol > 0, 2.0 * tb / np.where(vol > 0, vol, 1.0) - 1.0, 0.0)
        qv = b["quote_volume"].to_numpy(float) if "quote_volume" in b else None
        vwap = np.where(vol > 0, qv / np.where(vol > 0, vol, 1.0), b["close"].to_numpy(float)) \
            if qv is not None else (b["high"] + b["low"] + b["close"]).to_numpy(float) / 3.0
        lr = np.log(b["close"]).diff().fillna(0.0)
        sd = lr.ewm(span=288, min_periods=2).std().fillna(0.001).clip(lower=1e-5).to_numpy(float)
        ret_z = lr.to_numpy(float) / sd
        oi = b["oi"].to_numpy(float)
        fund = b["funding"].to_numpy(float) if "funding" in b else np.zeros(len(b))
        hi, lo = b["high"].to_numpy(float), b["low"].to_numpy(float)

        rows, snaps = [], []
        for i in range(len(b)):
            prev = oi[i - 1] if i else 0.0
            rows.append(self.step(hi[i], lo[i], vwap[i], prev, oi[i], imb[i], ret_z[i], fund[i]))
            if on_bar is not None:
                on_bar(i, self)
            if snapshot_every and (i + 1) % snapshot_every == 0:
                snaps.append((b.index[i], self.state()))
        return pd.DataFrame(rows, index=b.index), snaps

    # ---------- outputs ----------
    def state(self) -> pd.DataFrame:
        n = self.n
        m = self.size[:n] > 0
        return pd.DataFrame({"entry": self.entry[:n][m], "side": self.side[:n][m],
                             "lev": self.lev[:n][m], "coins": self.size[:n][m],
                             "liq_price": self.liq[:n][m]})

    def density(self, lo: float, hi: float, bin_width: float, usd: bool = True,
                state: pd.DataFrame | None = None) -> pd.DataFrame:
        s = self.state() if state is None else state
        edges = np.arange(lo, hi + bin_width, bin_width)
        w = s["coins"] * (s["liq_price"] if usd else 1.0)
        out = {"price": 0.5 * (edges[:-1] + edges[1:])}
        for name, sd in (("long_liq", 1), ("short_liq", -1)):
            m = s["side"] == sd
            out[name], _ = np.histogram(s["liq_price"][m], bins=edges, weights=w[m])
        d = pd.DataFrame(out)
        d["total"] = d["long_liq"] + d["short_liq"]
        return d

    def clusters(self, ref_price: float, bin_width: float, window_pct: float = 0.10,
                 smooth_bins: float = 2.0, top: int = 6, prominence_frac: float = 0.10,
                 state: pd.DataFrame | None = None) -> pd.DataFrame:
        d = self.density(ref_price * (1 - window_pct), ref_price * (1 + window_pct),
                         bin_width, state=state)
        if d["total"].sum() == 0:
            return pd.DataFrame(columns=["price", "mass_usd", "side", "dist_pct"])
        sm = gaussian_filter1d(d["total"].to_numpy(), smooth_bins)
        pk, _ = find_peaks(sm, prominence=prominence_frac * sm.max())
        k = int(2 * smooth_bins)
        rows = []
        for i in pk:
            sl = slice(max(0, i - k), i + k + 1)
            lm, sm_ = d["long_liq"].iloc[sl].sum(), d["short_liq"].iloc[sl].sum()
            px = d["price"].iloc[i]
            rows.append(dict(price=px, mass_usd=lm + sm_,
                             side="long_liq" if lm >= sm_ else "short_liq",
                             dist_pct=(px / ref_price - 1) * 100))
        return pd.DataFrame(rows, columns=["price","mass_usd","side","dist_pct"]).sort_values("mass_usd", ascending=False).head(top).reset_index(drop=True)
