"""Combined close-confirmed daily sweep and FVG reversal replay."""
from dataclasses import dataclass, replace
import re

import numpy as np
import pandas as pd

from .engine import BacktestResult
from .execution import ExecutionConfig, FILL_COLUMNS
from .journal import analyze, check_sample
from .prompt import translate
from .rule_strategy import FVG_SEQUENCE, day_low_then_gap_break, operand


def supports_mirror(spec):
    return (spec.entry == FVG_SEQUENCE + " above 0" and spec.range_stop == ("day", 0)
            and bool(spec.target_r) and not any((spec.exit, spec.trail, spec.trail_r,
                                                spec.hour_exit, spec.entry_hour_low)))


@dataclass(frozen=True)
class ShortRisk:
    stop_buffer_pct: float
    target_r: float


def parse_english_rules(text):
    parts = re.split(r"\b(?:short\s+sell|sell\s+short|go\s+short|enter\s+short|short)\s+(?:when|if)\s+", text, flags=re.I)
    if len(parts)==1:
        return translate(text), None
    if len(parts)!=2 or not parts[0].strip():
        raise ValueError("Supply one long rule followed by one short rule.")
    long_rule = translate(parts[0].strip())
    if not supports_mirror(long_rule):
        raise ValueError("The combined FVG replay requires the previous-day low reversal on the long side.")
    short_text = " ".join(parts[1].lower().split())
    short_text = re.sub(r"\bbreak dow (?=of\b|through\b)", "break down ", short_text)
    previous = r"(?:the )?(?:previous|prev\.?|prior) day high"
    number = r"(\d+(?:\.\d+)?|\.\d+)"
    match = re.fullmatch(
        r"(?:close|closes|closing) (?:is )?above "+previous+
        r"\s+(?:and then|then|and) (?:a )?(?:break\s*down (?:of|through)|close below) "
        r"(?:the |a )?(?:positive|bullish) (?:fvg|fair value gap)[.,;]?\s+"
        r"stop loss (?:at )?(?:"+number+r"\s*% above )?"+previous+
        r"[.,;]?\s+(?:and )?(?:target|take profit) "+number+r"\s*r[.]?", short_text)
    if not match:
        raise ValueError("Check the short rule. Specify the close above the previous day high, then the breakdown of a bullish FVG, the stop at or above that high, and the R target.")
    buffer, target = float(match[1] or 0), float(match[2])
    if not (0<=buffer<100 and 0<target and np.isfinite(target)):
        raise ValueError("The short stop buffer must be below 100% and the R target must be positive and finite.")
    return long_rule, ShortRisk(buffer, target)


class FvgReversal:
    name = "Previous-day reversal · long and short"

    def __init__(self, bars, spec, short_risk):
        self.stops = {
            1: operand("previous day low", bars).to_numpy() * (1-spec.stop_buffer_pct/100),
            -1: operand("previous day high", bars).to_numpy() * (1+short_risk.stop_buffer_pct/100),
        }
        self.multiple = {1: spec.target_r, -1: short_risk.target_r}
        self.description = (
            "Long after a previous-day low sweep and bearish gap breakout. Short after the mirrored "
            "previous-day high sweep and bullish gap breakdown. Both signals require the closing "
            "reclaim on a later bar of the same UTC day. "
            f"Long stop {spec.stop_buffer_pct:g}% below the prior low, target {spec.target_r:g}R. "
            f"Short stop {short_risk.stop_buffer_pct:g}% above the prior high, target {short_risk.target_r:g}R. "
            "One position, up to 1x entry notional. Close-confirmed exits fill next open. "
            "Synthetic shorts on spot candles exclude borrow, funding and liquidation."
        )

    def directional_plan(self, i, entry, side):
        stop = self.stops[side][i]
        return dict(stop=stop, target=entry+self.multiple[side]*(entry-stop),
                    tag="Long" if side==1 else "Short")


def replay_both(bars, spec, capital, fee_bps, slip_bps, short_risk=None):
    if not supports_mirror(spec):
        raise ValueError("Combined replay requires the daily FVG reversal with a previous-day stop and R target.")
    check_sample(bars.timestamp)
    strategy = FvgReversal(bars, spec, short_risk or ShortRisk(spec.stop_buffer_pct,spec.target_r))
    signals = (day_low_then_gap_break(bars, 1)-day_low_then_gap_break(bars, -1)).to_numpy()
    return replay_signals_both(bars,strategy,signals,capital,fee_bps,slip_bps)


def replay_signals_both(bars,strategy,signals,capital,fee_bps,slip_bps):
    costs = ExecutionConfig.legacy(fee_bps/10000, slip_bps/10000)
    cash, quantity = capital, 0.
    side = pending = 0
    stop = target = np.nan
    fills, curve = [], []
    for i, bar in enumerate(bars.itertuples()):
        if side and pending==0:
            fill = costs.fill(bar.timestamp, bar.open, -side, abs(quantity), "taker", None)
            cash += side*fill["notional"]-fill["fee"]
            fills.append(fill)
            quantity, side = 0., 0
        elif not side and pending and cash>0:
            entry = costs.price(bar.open, pending, 1., "taker", None)
            plan = strategy.directional_plan(i-1, entry, pending)
            if pending*(entry-plan["stop"])>0 and plan["target"]>0:
                size = cash/(entry*(1+costs.fee_rate("taker")))
                fill = costs.fill(bar.timestamp, bar.open, pending, size, "taker", None)
                side, quantity = pending, pending*size
                cash -= side*fill["notional"]+fill["fee"]
                fills.append(fill)
                stop, target = plan["stop"], plan["target"]
        if side:
            exit_due = side*(bar.close-stop)<=0 or side*(bar.close-target)>=0
            pending = 0 if exit_due else side
        else:
            pending = signals[i]
        equity = cash+quantity*bar.close
        curve.append((bar.timestamp,bar.close,cash,quantity,side,equity))
    curve = pd.DataFrame(curve,columns=["timestamp","close","cash","quantity","position","equity"])
    result = BacktestResult(curve,pd.DataFrame(fills,columns=FILL_COLUMNS),capital,cash,equity,
                            100*(equity/capital-1))
    report = analyze(bars,result,strategy)
    for trade in report["trades"]:
        trade["entry_price"] = trade.pop("buy")
        trade["exit_price"] = trade.pop("sell")
        trade["direction"] = trade["tag"]
    report["execution"] = costs.provenance()
    return replace(result,journal=report)
