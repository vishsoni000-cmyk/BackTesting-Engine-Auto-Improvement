"""A reviewable interpretation of the six-line scored liquidity brief."""
import re

BRIEF = """Price sweeps Sellside Liquidity (+1 point)
Price enters a fresh, unmitigated bullish Order Block in the Discount Zone (+2 points)
Price triggers a Market Structure Shift (MSS) leaving a bullish FVG (+1 point)
Bullish Break of Structure (BOS) confirmed (+2 points)
Stop Loss Condition: Set 3% below the entry price (or below the structural low of the Order Block)
Target Conditions: Target +6% Take Profit (1:2 R:R), trail a 2% stop after 1% profit, or exit immediately on an opposing bearish Break of Structure (BOS)"""


def matches(text):
    text = re.sub(r"^\s*entry conditions\s*\(score threshold\s*(?:≥|>=)\s*3 points\)\s*:\s*", "", text, flags=re.I)
    def words(value):
        return " ".join(value.lower().replace("\\", " ").split()).rstrip(".")
    return words(text) == words(BRIEF)


class LiquidityScore:
    name = "Scored bullish liquidity setup"

    def __init__(self, period, structural):
        self.period = period
        self.structural = structural
        self.description = (
            f"At each close, score that candle only. Use the preceding {period} completed candles for the range. "
            "A wick below its low and close back above earns 1. A close above its high earns 2 for BOS. "
            "If the last break was bearish and this bullish break leaves a three-candle gap "
            "(low above the high two bars ago), add 1 for MSS. A bullish break registers the latest down "
            "candle within the range as a block, using its full high and low. Its first subsequent touch "
            "earns 2 if the touched portion overlaps the lower half of the preceding range and the close "
            "holds the block low. A touch consumes the block; a close below it invalidates it. "
            "Enter long next open on at least 3 points. "
            + ("Require a scored block touch and freeze the stop 0.01% below its low." if structural else "Stop 3% below fill.")
            + " Target 6% above fill. Once a close gains 1%, trail 2% below the highest close. "
            "Exit on the first close breaching a stop, reaching target, or breaking the preceding range low. Fill next open."
        )

    def accepts_entry(self, stamp, price):
        return not self.structural or self.stop < price

    def prepare_decisions(self, bars):
        high = bars.high.shift().rolling(self.period).max().to_numpy()
        low = bars.low.shift().rolling(self.period).min().to_numpy()
        h, l, o, c = (bars[k].to_numpy() for k in ("high","low","open","close"))
        block = down = None
        bias = 0
        peak = self.stop = 0.
        def decide(i, qty, entry):
            nonlocal block, down, bias, peak
            up, bear = c[i] > high[i], c[i] < low[i]
            sweep = l[i] < low[i] < c[i]
            shift = up and bias == -1 and i >= 2 and l[i] > h[i-2]
            touch = False
            if block is not None:
                bottom, top = block
                if l[i] <= top and h[i] >= bottom:
                    touch = c[i] >= bottom and max(l[i],bottom) <= (high[i]+low[i])/2
                    block = None
                elif c[i] < bottom:
                    block = None
            if up and down is not None and i-down <= self.period:
                block = (l[down], h[down])
                down = None
            if c[i] < o[i]:
                down = i
            if up or bear:
                bias = 1 if up else -1
            if qty:
                peak = max(peak,c[i],entry)
                stop = self.stop if self.structural else entry*.97
                if peak >= entry*1.01:
                    stop = max(stop,peak*.98)
                return int(not (bear or c[i] <= stop or c[i] >= entry*1.06))
            peak = 0.
            if touch:
                self.stop = bottom*.9999
            return int(int(sweep)+2*int(touch)+int(shift)+2*int(up) >= 3 and (touch or not self.structural))
        return decide
