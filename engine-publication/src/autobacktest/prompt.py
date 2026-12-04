"""Translate a single trading description to a validated engine configuration."""
import re
import math
from dataclasses import dataclass

from .rule_strategy import FVG_SEQUENCE, conditions


EXAMPLE = ("Buy when the closing price crosses above the 20-period exponential moving average "
           "and RSI(14) is above 50. Exit when the close crosses below EMA(20). "
           "Use a 1% stop loss, a 2% take profit, and a 0.75% trailing stop.")


@dataclass(frozen=True)
class PromptRules:
    entry: str
    exit: str
    stop: float
    target: float
    trail: float
    repairs: tuple
    minutes: int | None = None
    range_stop: tuple | None = None
    target_r: float | None = None
    trail_r: float | None = None

    hour_exit: bool = False
    entry_hour_low: bool = False
    stop_buffer_pct: float = 0.

    def risk_summary(self):
        stop=(f"{self.range_stop[1]:.0%} up the previous {self.range_stop[0]} range"
              if self.range_stop else f"{self.stop:g}% below entry")
        target=f"{self.target_r:g}R" if self.target_r else f"{self.target:g}%"
        if self.range_stop and self.range_stop[1] in (0,1):
            period,fraction=self.range_stop
            stop=f"previous {period} {'high' if fraction else 'low'} at signal close, frozen for the trade"
            if self.stop_buffer_pct:
                stop=f"{self.stop_buffer_pct:g}% below "+stop
        if self.entry_hour_low:
            stop="lowest observed price this UTC hour through the signal close, frozen at entry"
        if not self.target:
            target="none"
        trail=f"{self.trail_r:g}R" if self.trail_r else f"{self.trail:g}%"
        timing=" Exit at the last decision-bar open before the next UTC hour." if self.hour_exit else ""
        return timing + f" Stop: {stop}. Target: {target}. Trail: {trail} from the highest close (0 disables)."

    def python(self):
        source = f'''from autobacktest.engine import BacktestEngine
from autobacktest.rule_strategy import DescribedStrategy, timeframe_bars


def backtest(candles, starting_cash=10000, fee_bps=10, slippage_bps=5, *, execution=None):
    strategy = DescribedStrategy(
        name="Prompt strategy",
        entry={self.entry!r},
        exit_rule={self.exit!r},
        stop_pct={self.stop!r},
        target_pct={self.target!r},
        trail_pct={self.trail!r},
        hour_exit={self.hour_exit!r}, entry_hour_low={self.entry_hour_low!r},
        range_stop={self.range_stop!r}, target_r={self.target_r!r}, trail_r={self.trail_r!r},
        stop_buffer_pct={self.stop_buffer_pct!r},
    )
    engine = BacktestEngine(starting_cash, fee_bps / 10000, slippage_bps / 10000, execution=execution)
    return engine.run(timeframe_bars(candles, {self.minutes!r}), strategy)
'''
        compile(source, "<prompt-strategy>", "exec")
        return source


def normalize_condition(value, repairs):
    original=value
    value=" ".join(value.split())
    value=re.sub(r"\b(?:the )?(upper|lower|midpoint) donchian(?: channel)?(?: band)?\s*\(?(\d+)\)?", r"donchian \1 \2", value)
    value=re.sub(r"\bdonchian(?: channel)?\s*\((\d+)\)\s*(upper|lower|midpoint)(?: band)?", r"donchian \2 \1", value)
    value=re.sub(r"\b(?:(?:the )?(?:market|price|candle) )?(?:closing|closes) (above|below)\b",r"close is \1",value)
    value=re.sub(
        r"\bclose (?:is )?below (?:the )?previous day low\s+(?:and then|and|then)\s+"
        r"(?:a )?(?:break\s*out of|close above|closes above) (?:the |a )?(?:negative|bearish) (?:fvg|fair value gap)\b",
        FVG_SEQUENCE+" above 0",value)
    value=re.sub(r"\b(bullish|bearish) fvg\b",r"\1 fair value gap",value)
    patterns = {
        "bullish engulfing": "previous close below previous open and close above open and open <= previous close and close >= previous open",
        "bearish engulfing": "previous close above previous open and close below open and open >= previous close and close <= previous open",
        "inside bar": "high below previous high and low above previous low",
        "bullish fair value gap": "low above two bars ago high",
        "bearish fair value gap": "high below two bars ago low",
        "previous low sweep and reclaim": "low below previous low and close above previous low",
        "previous high sweep and rejection": "high above previous high and close below previous high",
    }
    for phrase, definition in patterns.items():
        value=re.sub(r"\b(?:a |an )?"+phrase+r"(?: (?:pattern|forms))?\b",definition,value)
    for pattern,replacement in [
        (r"\b(?:the )?(?:market|price|candle) closes (above|below)\b",r"close is \1"),
        (r"\b(?:the )?market(?: price)?(?= (?:is |crosses |above|below))","close"),
        (r"\b(high|low) of (?:the )?(previous|prev|prior|last) (?:one |1[ -]?)?hour\b",r"previous hour \1"),
        (r"\b(?:previous|prev|prior|last) (?:completed |closed )?(?:one[ -]|1[ -]?)?(?:hourly candle|hours?|hr)\b","previous hour"),
        (r"\bprevious hour['’]s\b","previous hour"),
        (r"\b(?:prev\.?|prior)\s+(day|week)\b",r"previous \1"),
        (r"\b(previous (?:day|week))['’]s\b",r"\1"),
        (r"\b(high|low) (?:of|over) (?:the )?(last|previous) (\d+)[ -](?:min|minute)s?\b",r"last \3 minutes \1"),
        (r"\blast (\d+)[ -](?:min|minute)s? (high|low)\b",r"last \1 minutes \2"),
        (r"\s+(?:during|in) (?:the )?(?:last|final) (\d+) (?:mins?|minutes?) of (?:the )?(?:market|day|session)\b",
         lambda m:f" and minutes until day end <= {int(m[1])}"),
        (r"\b(?:the )?closing price\b|\bprice\b","close"),
        (r"\bthe\s+",""), (r"\bcross(?:ess|ses|se|es)?\s+(over|under)\b",lambda m:"crosses "+("above" if m[1]=="over" else "below")),
        (r"\b(?:crossess|crossses|cross|crosss)\b","crosses"),
        (r"\b(?:greater|higher) than\b","above"),(r"\b(?:less|lower) than\b","below"),
        (r"\bexponential moving average\b","ema"),(r"\bsimple moving average\b","sma"),
        (r"\brelative strength index\b","rsi"),
        (r"\b(\d+)[ -](?:period|bar)\s+(ema|sma|rsi)\b",r"\2(\1)"),
        (r"\b(ema|sma|rsi)\s*\(?\s*(\d+)\s*\)?",lambda m:f"{m[1]}({m[2]}) "),
    ]:
        value=re.sub(pattern,replacement,value)
    value=" ".join(value.split())
    from .rule_strategy import Scored
    parsed=conditions(value)
    if isinstance(parsed, Scored):
        parsed = [clause for _, group in parsed.groups for clause in group]
    for left,_,right in parsed:
        for term in (left,right):
            m=re.fullmatch(r"(sma|ema|rsi)\((\d+)\)",term)
            if m and not 2<=int(m[2])<=10000:
                raise ValueError(f"Choose a period between 2 and 10000 for {term}.")
    if original!=value:
        repairs.append(f"{original} → {value}")
    return value


def translate(prompt):
    text=prompt.lower().strip()
    for pattern,replacement in (
        (r"\b(?:flatten|close out)(?: (?:the |my )?(?:trade|position))?\b","exit"),
        (r"\b(?:go flat|square off)\b","exit"),
        (r"\b(?:sl|stoploss)\b","stop loss"),
        (r"\b(?:tp|take-profit)\b","take profit"),
        (r"\b(?:yesterday['’]s)\b","previous day"),
        (r"\bpreceding\b","previous"),
        (r"\b(?:prev\.?|prior|last)\s+(day|week|month|swing)\b",r"previous \1"),
        (r"\b(previous (?:day|week|month|swing))['’]s\b",r"\1"),
        (r"\b(high|low) of (?:the )?previous (day|week|month|swing)\b",r"previous \2 \1"),
        (r"\bprev\.(?=\s)","previous"),
        (r"\b(?:without|no) (?:a |any |fixed )?(?:take profit|profit target|target)\b","no target"),
        (r"\b(?:hour rolls over|hour changes)\b","next hour opens"),
    ):
        text=re.sub(pattern,replacement,text)
    text=re.sub(r"\bprev\.(?=\s+(?:day|week))","previous",text)
    repairs=[]
    found={}
    tf=r"\bon (?:the |a )?(\d+)[ -]*(min(?:ute)?s?|m|hours?|h|days?|d)\s+(?:time\s*frame|chart)\b"
    matches=re.findall(tf,text)
    if len(matches)>1:
        raise ValueError("Specify one decision timeframe per strategy.")
    minutes=None
    if matches:
        n,unit=matches[0]
        minutes=int(n)*(60 if unit.startswith("h") else 1440 if unit.startswith("d") else 1)
        if minutes<1 or 1440%minutes:
            raise ValueError("Choose a positive timeframe that divides the UTC trading day.")
        text=re.sub(tf,"",text)
    text=re.sub(r"\s+(?:and\s+)?(?=(?:stop loss|target|trailing stop) will be\b)","; ",text)
    text=re.sub(r"\bwill be (?:the )?","",text)
    numeric=r"(\d+(?:\.\d+)?|\.\d+)"
    range_stop=target_r=trail_r=None
    stop_buffer_pct=0.
    # Separate prose sentences while preserving decimal percentages.
    parts=re.split(r"[;\n,]+|\.(?=\s|$)|\s+and\s+(?=(?:use |set |exit |sell |(?:a |an )?\d+(?:\.\d+)?\s*%))",text)
    # Locate clause starts independently of punctuation, retaining AND inside comparisons.
    boundary = (r"(?<!%)(?<!percent)\s+(?:and\s+)?(?=(?:exit|sell|close (?:the )?position|stop[ -]loss|"
                r"(?:buy|enter long|go long) (?:if|when)|target (?=\d)|take profit (?=\d)|"
                r"trailing stop (?=\d)|no target)\b)")
    parts=[part for sentence in parts for part in re.split(boundary,sentence)]
    hour_exit=entry_hour_low=False
    for raw in parts:
        part=re.sub(r"^(?:and\s+)?(?:please\s+)?(?:i (?:want to |would like to )?)?","",raw.strip())
        if not part:
            continue
        part=re.sub(r"^close (?:the )?position\b","exit",part)
        if re.fullmatch(r"(?:exit|sell) (?:just )?before (?:the )?(?:next hour (?:opens|begins|starts)|(?:current |this |the )?hour (?:ends|closes))",part):
            if hour_exit:
                raise ValueError("Repeated hourly exit instruction.")
            hour_exit=True
            continue
        rule=re.fullmatch(r"(buy|enter(?: long)?|go long|entry|sell|exit)(?:\s+(?:if|when))?\s*[:=]?\s+(.+)",part)
        if rule:
            key="exit" if rule[1] in ("exit","sell") else "entry"
            try:
                val=normalize_condition(rule[2],repairs)
            except ValueError as error:
                raise ValueError(f"Check the {key} rule: {error}") from error
        else:
            part=re.sub(r"^(?:(?:use|set)\s+)?(?:a\s+|an\s+)?","",part)
            level=re.fullmatch(r"stop loss (?:at )?"+numeric+r"% (?:of|up) (?:the )?(?:prev|previous) (day|week|month)(?: range)?(?: from low to high)?",part)
            reference=re.fullmatch(r"stop loss (?:at |is |to )?(?:the )?previous (day|week|month|swing) (low|high)",part)
            buffer=re.fullmatch(r"stop loss (?:below "+numeric+r"\s*%\s+from|"+numeric+r"\s*%\s+below) (?:the )?previous (day|week|month|swing) (low|high)",part)
            reward=re.fullmatch(r"(?:target|take profit) (?:risk\s*:\s*reward\s+1\s*:\s*"+numeric+"|"+numeric+r"\s*r)",part)
            trailing=re.fullmatch(r"trailing stop "+numeric+r"\s*r",part)
            if level or reference or buffer or reward or trailing:
                if buffer:
                    key,val="stop",1.
                    stop_buffer_pct=float(buffer[1] or buffer[2])
                    if not 0<=stop_buffer_pct<100:
                        raise ValueError("Choose a stop buffer from 0% to less than 100% of the reference price.")
                    range_stop=(buffer[3],float(buffer[4]=="high"))
                elif reference:
                    key,val="stop",1.
                    range_stop=(reference[1],float(reference[2]=="high"))
                elif level:
                    key,val="stop",1.
                    range_stop=(level[2],float(level[1])/100)
                    if not 0<=range_stop[1]<=1:
                        raise ValueError("Range-stop percentage must be between 0 and 100.")
                elif reward:
                    key,val="target",1.
                    target_r=float(reward[1] or reward[2])
                else:
                    key,val="trail",0.
                    trail_r=float(trailing[1])
                if key in found or (reward and not (0<target_r and math.isfinite(target_r))) or (trailing and not math.isfinite(trail_r)):
                    raise ValueError(f"Invalid or repeated {key} setting.")
                found[key]=val
                continue
            names=r"(stop[ -]?loss|take[ -]?profit|profit target|target|trailing stop)"
            pct=r"(\d+(?:\.\d+)?|\.\d+)\s*(?:%|percent)"
            before=re.fullmatch(pct+r"\s+"+names,part)
            after=re.fullmatch(names+r"\s*(?:(?:at|of|to|is)\s+|[:=]\s*)?"+pct,part)
            if re.fullmatch(r"(?:no|without (?:a )?)\s*(?:profit target|target|take profit)",part):
                key,val="target",0.
            elif re.fullmatch(r"stop[ -]loss (?:at |is |to )?(?:the )?(?:entry[ -]hour(?: candle)?(?:'s)? low|low of (?:the )?entry[ -]hour(?: candle)?)",part):
                key,val="stop",1.
                entry_hour_low=True
            elif part in ("no trailing stop","disable trailing stop"):
                key,val="trail",0.
            elif before or after:
                number,label=before.groups() if before else after.groups()[::-1]
                key="trail" if label=="trailing stop" else "stop" if label.startswith("stop") else "target"
                val=float(number)
                if not (0<val<=10000 if key=="target" else 0<=val<100 if key=="trail" else 0<val<100):
                    raise ValueError(f"Invalid {label} percentage: {number}%.")
            else:
                raise ValueError(f'Clarify “{raw.strip()}”. Use a measurable indicator comparison or an explicit risk percentage.')
        if key in found:
            raise ValueError(f"Two {key} instructions were supplied. Combine conditions with AND or choose one setting.")
        found[key]=val
    missing=[label for key,label in (("entry","entry condition"),("stop","stop-loss percentage"),("target","take-profit percentage")) if key not in found]
    if missing:
        raise ValueError("Please specify "+", ".join(missing)+".")
    return PromptRules(found["entry"],found.get("exit",""),found["stop"],found["target"],found.get("trail",0.),tuple(repairs),minutes,range_stop,target_r,trail_r,hour_exit,entry_hour_low,stop_buffer_pct)
