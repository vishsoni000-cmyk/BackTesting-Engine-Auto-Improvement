"""Build the offline HTML dashboard from saved run artifacts."""

import ast
import calendar
import json
import math
from html import escape

import numpy as np
import pandas as pd

from .metrics import _longest_run, _profit_factor


_STYLE = """
* { box-sizing: border-box }
body { margin: 0; background: white; color: #202631; font: 15px/1.5 system-ui, sans-serif }
main { max-width: 1440px; margin: auto; padding: 24px clamp(16px, 4vw, 52px) }
h1 { margin: 0 0 16px; font-size: 1.75rem }
h2 { margin: 22px 0 10px; font-size: 1.25rem }
h3 { margin: 0 0 8px; font-size: 1rem }
.group { font-variant: small-caps; letter-spacing: .05em }
.banner { border: 1px solid #d7b761; background: #fff5d8; padding: 10px 14px; font-weight: 700 }
.banner, .headline { margin-bottom: 10px }
nav { display: flex; overflow-x: auto; gap: 2px; padding: 4px; background: #eef0f3;
  border: 1px solid #d9dce2; border-radius: 8px }
button { flex: 1 0 auto; border: 0; border-radius: 5px; color: #344056; background: transparent;
  font: inherit; padding: 8px 11px; cursor: pointer }
button[aria-selected=true] { background: white; color: #181e27; box-shadow: 0 1px 3px #bbc1cb }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr)); gap: 8px }
.card, figure, .month { background: #f6f7f8; border: 1px solid #d9dce2; border-radius: 7px; padding: 12px }
.label { font-weight: 600 }
.value { font: 600 1.4rem ui-monospace, monospace; overflow-wrap: anywhere; margin: 5px 0 }
small, .muted { color: #4e596b }
.positive { color: #087543 }
.negative { color: #b12931 }
.verdict { display: inline-block; border-radius: 4px; padding: 2px 7px; font-weight: 700 }
.accept { background: #e0f4e8; color: #087543 }
.reject { background: #fbe4e5; color: #b12931 }
.inconclusive { background: #fff1ce; color: #805500 }
#improvements article { margin-bottom: 12px }
.table { overflow-x: auto; margin-bottom: 14px }
table { border-collapse: collapse; width: 100% }
th, td { text-align: left; border-bottom: 1px solid #dce0e6; padding: 7px 10px }
th { background: #f0f2f5 }
td { font-variant-numeric: tabular-nums; overflow-wrap: anywhere }
figure { margin: 10px 0; overflow-x: auto }
figcaption { font-weight: 600; margin-bottom: 5px }
svg { display: block; width: 100%; min-width: 640px; height: auto }
svg text { font: 13px system-ui, sans-serif; fill: #344056 }
.calendar { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 355px), 1fr)); gap: 10px }
.week { display: grid; grid-template-columns: repeat(7, minmax(0, 1fr)); gap: 3px }
.day { min-height: 62px; background: #e8ebef; border-radius: 3px; padding: 3px; overflow: hidden }
.day.positive { background: #d9f2e4 }
.day.negative { background: #fbe3e4 }
.day span { display: block; font-size: .75rem; overflow-wrap: anywhere }
.month header { margin-bottom: 8px }
"""

_TABS = {
    "overview": "Overview", "equity": "Equity", "calendar": "Calendar", "daily": "Daily P&L",
    "time": "Time & Day", "distributions": "Distributions", "risk": "Risk (R)",
    "trades": "Trade Log", "improvements": "Improvements", "import-strategy": "Import Strategy",
    "assumptions": "Assumptions",
}
_SWITCH_TABS = """
const tabs = document.querySelectorAll('[role=tab]');
for (const tab of tabs) tab.onclick = () => {
  for (const other of tabs) {
    other.setAttribute('aria-selected', String(other === tab));
    document.getElementById(other.getAttribute('aria-controls')).hidden = other !== tab;
  }
  if (tab.id === 'tab-import-strategy') {
    const frame = document.getElementById('strategy-import-app');
    if (!frame.hasAttribute('src')) frame.src = frame.dataset.src;
  }
};
"""
_LOG_FIELDS = ("entry_time", "side", "entry_price", "exit_price", "exit_reason", "qty",
               "gross_pnl", "costs", "net_pnl", "split")
_LOG_HEADERS = ("Entry time", "Side", "Entry", "Exit", "Exit reason", "Qty",
                "Gross", "Costs", "Net", "Split")
_HOLD_BUCKETS = ("<=1h", "1-4h", "4-12h", "12-24h", "1-3d", ">3d")
_R_BUCKETS = ("<=-3", "-3..-2", "-2..-1", "-1..0", "0..1", "1..2", "2..3", "3..5", ">5")


def _read(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _text(value):
    if value is None or (isinstance(value, (float, np.floating)) and not math.isfinite(value)):
        return "n/a"
    if isinstance(value, dict):
        return ", ".join(f"{_text(key)}: {_text(item)}" for key, item in value.items())
    if isinstance(value, list):
        return ", ".join(map(_text, value))
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (float, np.floating)):
        return _fmt(value, "ratio")
    # Preserve artifact text while keeping URLs out of the standalone source.
    return escape(str(value)).replace("://", "&#58;//")


def _fmt(value, unit="number"):
    number = _number(value)
    if number is None:
        return "n/a"
    if unit == "count":
        return f"{int(number):,}"
    if unit == "percent":
        return f"{number:.1%}"
    if unit == "ratio":
        return f"{number:,.3f}"
    if unit == "hours":
        return f"{number:,.2f} h"
    return f"{number:,.2f}"


def _sign(value):
    return "positive" if value > 0 else "negative" if value < 0 else ""


def _colored(value, unit="number"):
    number = _number(value)
    css = _sign(number) if number is not None else ""
    return f'<span class="{css}">{_fmt(number, unit)}</span>'


def _table(headers, rows, signed=(), render=None):
    heading = "".join(f"<th scope=\"col\">{_text(header)}</th>" for header in headers)
    body = []
    for row in rows:
        cells = [render(row, index, value) if render is not None else
                 _colored(value) if index in signed else _text(value) for index, value in enumerate(row)]
        body.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>")
    if not body:
        body.append(f'<tr><td colspan="{len(headers)}">n/a</td></tr>')
    return f'<div class="table"><table><thead><tr>{heading}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def _cards(title, cards):
    content = []
    for label, value, subtitle, unit in cards:
        content.append(f'<article class="card"><div class="label">{_text(label)}</div>'
                       f'<div class="value">{_colored(value, unit)}</div><small>{_text(subtitle)}</small></article>')
    heading = f'<h2 class="group">{_text(title)}</h2>' if title else ""
    return heading + '<div class="cards">' + "".join(content) + "</div>"


def _cost(row):
    item = _number(row.get("total_costs"))
    if item is not None:
        return item
    item = _number(row.get("costs"))
    if item is not None:
        return item
    try:
        items = ast.literal_eval(row.get("cost_items", ""))
    except (SyntaxError, ValueError):
        return None
    return _number(items.get("total")) if isinstance(items, dict) else None


def _test_open(run_dir):
    try:
        access = _read(run_dir / "test_access.json", {})
    except (OSError, ValueError):
        return False
    return (isinstance(access, dict) and access.get("opened") is True
            and access.get("run_id", run_dir.name) == run_dir.name
            and access.get("split", "test") == "test")


def _load_trades(run_dir, splits):
    trades = pd.read_csv(run_dir / "trades.csv", keep_default_na=False, float_precision="round_trip")
    trades = trades.loc[trades["split"].isin(splits)].copy()
    trades["costs"] = pd.Series((_cost(row) for row in trades.to_dict("records")),
                                index=trades.index, dtype=float)
    for column in ("net_pnl", "gross_pnl", "qty", "risk_per_unit"):
        if column in trades:
            trades[column] = trades[column].map(_number).astype(float)
    entry = trades["entry_time"].map(lambda value: pd.to_datetime(value, utc=True, errors="coerce"))
    exit_time = trades.get("exit_time", pd.Series("", index=trades.index))
    exit_stamp = exit_time.map(lambda value: pd.to_datetime(value, utc=True, errors="coerce"))
    trades["entered"] = pd.to_datetime(entry, utc=True)
    trades["exited"] = pd.to_datetime(exit_stamp, utc=True)
    trades["hold"] = (trades["exited"] - trades["entered"]).dt.total_seconds() / 3600
    trades["date"] = trades["exited"].dt.normalize()
    if "status" in trades:
        opened = trades["status"].eq("open")
    else:
        opened = trades["exited"].isna() & trades["net_pnl"].isna()
    closed = trades.loc[~opened]
    return closed, trades.loc[opened]


def _divide(numerator, denominator):
    if _number(numerator) is not None and _number(denominator) not in (None, 0):
        return numerator / denominator
    return None


def _sum(series):
    return series.sum(skipna=False)


def _daily(trades):
    grouped = trades.groupby("date")
    daily = grouped["net_pnl"].agg(trades="size", net=_sum)
    daily["cumulative"] = daily["net"].cumsum(skipna=False)
    return daily


def _drawdown(cumulative, capital):
    if not len(cumulative) or not np.isfinite(cumulative).all():
        return np.array([]), None
    equity = cumulative if capital is None else capital + cumulative
    starting_equity = 0 if capital is None else capital
    peaks = np.maximum.accumulate(np.r_[starting_equity, equity])[1:]
    depths = peaks - equity
    deepest = depths.argmax()
    fraction = None
    if capital is not None and peaks[deepest] > 0:
        fraction = _divide(depths[deepest], peaks[deepest])
    return depths, fraction


def _k_ratio(cumulative):
    if len(cumulative) < 3 or not np.isfinite(cumulative).all():
        return None
    x = np.arange(len(cumulative), dtype=float)
    x -= x.mean()
    y = cumulative - cumulative.mean()
    x_squared = x @ x
    slope = (x @ y) / x_squared
    residuals = y - slope * x
    standard_error = math.sqrt((residuals @ residuals) / (len(y) - 2) / x_squared)
    if np.max(np.abs(residuals)) <= np.finfo(float).eps * np.max(np.abs(y)):
        return None
    return _divide(slope, standard_error)


def _metric(metrics, key):
    value = metrics.get(key)
    return value.get("value") if isinstance(value, dict) else value


def _quality_card(metrics, key):
    parts = [f"{split.title()} {_fmt(_metric(metrics.get(split, {}), key), 'ratio')}"
             for split in ("train", "validation")]
    pooled = _metric(metrics, key)
    label = "Pooled" if _number(pooled) is not None else "Pooled unavailable"
    return key.title(), pooled, f"{label} · {' · '.join(parts)}", "ratio"


def _direction(trades, side):
    side_pnl = trades.loc[trades["side"].eq(side), "net_pnl"]
    count = len(side_pnl)
    win_rate = _divide((side_pnl > 0).sum(), count)
    return side.title(), count, _fmt(win_rate, "percent"), _sum(side_pnl), side_pnl.mean(skipna=False)


def _overview(trades, daily, cumulative, depths, drawdown_pct, metrics):
    pnl = trades["net_pnl"]
    n = len(pnl)
    up, down = pnl > 0, pnl < 0
    wins, losses = pnl[up], pnl[down]
    scratches = (pnl == 0).sum()
    net, gross, costs = (_sum(trades[field]) for field in ("net_pnl", "gross_pnl", "costs"))
    win_rate = _divide(len(wins), n)
    avg_win, avg_loss = wins.mean(), losses.mean()
    rr = _divide(avg_win, abs(avg_loss))
    kelly_loss = _divide(1 - win_rate, rr) if win_rate is not None else None
    expectancy = pnl.mean(skipna=False)
    deviation = pnl.std(ddof=1, skipna=False)
    sqn = _divide(math.sqrt(n) * expectancy, deviation)
    depth = depths.max() if len(depths) else None
    long, short = (_direction(trades, side) for side in ("long", "short"))
    complete = n == pnl.count()
    direction = _table(("Side", "Trades", "Win rate", "Net P&L", "Avg P&L"),
                       (long, short), signed=(3, 4))
    return "".join((
        _cards("Money", (
            ("Net P&L", net, "After recorded costs and funding", "number"),
            ("Gross P&L", gross, "Before recorded costs and funding", "number"),
            ("Costs", costs, f'{_fmt(_divide(costs, abs(gross)), "percent")} of |gross|', "number"),
            ("Volume", _sum(trades["qty"]), "Total quantity", "number"),
        )),
        _cards("Counts", (
            ("Trades", n, "Closed trades", "count"),
            ("Wins", len(wins) if complete else None, "Positive net P&L", "count"),
            ("Losses", len(losses) if complete else None, "Negative net P&L", "count"),
            ("Scratches", scratches if complete else None, "Zero net P&L", "count"),
            ("Win rate", win_rate if complete else None, "Wins per closed trade", "percent"),
        )),
        _cards("Averages & Extremes", (
            ("Expectancy per trade", expectancy, "Mean net P&L", "number"),
            ("Avg win", avg_win, "Winning trades", "number"),
            ("Avg loss", avg_loss, "Losing trades", "number"),
            ("Largest gain", wins.max(), "Highest winning P&L", "number"),
            ("Largest loss", losses.min(), "Lowest losing P&L", "number"),
        )),
        _cards("Ratios", (
            ("Profit factor", _profit_factor(pnl) if complete else None, "Total wins / absolute total losses", "ratio"),
            ("Risk:Reward", rr, "Avg win / absolute avg loss", "ratio"),
            ("Kelly %", win_rate - kelly_loss if kelly_loss is not None and complete else None,
             "Win rate less loss rate / risk:reward", "percent"),
            ("Std dev of trade P&L", deviation, "Sample standard deviation", "number"),
        )),
        _cards("Quality", (
            ("SQN", sqn, "Trade mean scaled by sample deviation and count", "ratio"),
            _quality_card(metrics, "sharpe"),
            _quality_card(metrics, "sortino"),
            ("K-ratio", _k_ratio(cumulative), "Cumulative P&L slope / slope standard error", "ratio"),
            ("Prob. not random", math.erf(abs(sqn) / math.sqrt(2)) if sqn is not None else None,
             "One minus the two-sided normal-approximation p-value", "percent"),
        )),
        _cards("Path", (
            ("Max drawdown", depth, f'{_fmt(drawdown_pct, "percent")} off peak', "number"),
            ("Recovery factor", _divide(net, depth), "Net P&L / max drawdown", "ratio"),
            ("Consistency", _divide((daily["net"] > 0).sum(), len(daily)) if daily["net"].notna().all() else None,
             "Positive traded days", "percent"),
            ("Max win streak", _longest_run(up) if complete else None, "Consecutive wins", "count"),
            ("Max loss streak", _longest_run(down) if complete else None, "Consecutive losses", "count"),
        )),
        _cards("Hold & Direction", (
            ("Avg hold", trades["hold"].mean(skipna=False), "Closed trades", "hours"),
            ("Avg hold (wins)", trades.loc[up, "hold"].mean(skipna=False), "Winning trades", "hours"),
            ("Avg hold (losses)", trades.loc[down, "hold"].mean(skipna=False), "Losing trades", "hours"),
            ("Long P&L", long[3], f"{long[1]:,} trades", "number"),
            ("Short P&L", short[3], f"{short[1]:,} trades", "number"),
        )),
        "<h2>Long vs Short</h2>", direction,
    ))


def _chart(title, values, kind="bar", labels=None, unit="number"):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    caption = f"<figcaption>{_text(title)}</figcaption>"
    if not len(finite):
        return f"<figure>{caption}<p>n/a</p></figure>"

    left, right, top, bottom = 110, 1174, 16, 200
    low, high = min(0, finite.min()), max(0, finite.max())
    span = high - low or 1

    def y(value):
        return bottom - (value - low) * (bottom - top) / span

    step = (right - left) / len(values)
    centers = left + (np.arange(len(values)) + 0.5) * step
    zero = y(0)
    elements = []
    for tick in np.linspace(low, high, 5) if high != low else [0]:
        row = y(tick)
        elements.append(f'<path d="M{left} {row:.2f}H{right}" stroke="#d1d6df"/>'
                        f'<text x="{left - 8}" y="{row + 4:.2f}" text-anchor="end">{_fmt(tick, unit)}</text>')

    if kind == "bar":
        width = min(step * 0.78, 48)
        for index, (x, value) in enumerate(zip(centers, values)):
            if not math.isfinite(value):
                continue
            color = "#087543" if value > 0 else "#b12931" if value < 0 else "#8e98a8"
            point = y(value)
            title = f"{labels[index]} · {_fmt(value, unit)}" if labels is not None else _fmt(value, unit)
            elements.append(f'<rect x="{x - width / 2:.2f}" y="{min(point, zero) if value else zero - 0.5:.2f}" '
                            f'width="{width:.2f}" height="{abs(point - zero) if value else 1:.2f}" fill="{color}">'
                            f'<title>{_text(title)}</title></rect>')
    else:
        points = " ".join(f"{x:.2f},{y(value):.2f}" for x, value in zip(centers, values))
        if kind == "area":
            elements.append(f'<polygon points="{centers[0]:.2f},{zero:.2f} {points} '
                            f'{centers[-1]:.2f},{zero:.2f}" fill="#f4bfc2"/>')
        color = "#b12931" if kind == "area" else "#365ea8"
        elements.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>')
        if len(values) == 1:
            elements.append(f'<circle cx="{centers[0]:.2f}" cy="{y(values[0]):.2f}" r="3" fill="{color}"/>')

    if labels is not None:
        label_width = max(len(str(label)) for label in labels) * 7 + 8
        shown = min(len(values), max(2, (right - left) // label_width), 24 if kind == "bar" else 8)
        indexes = np.linspace(0, len(values) - 1, shown, dtype=int)
        for index in indexes:
            x = centers[index]
            anchor = "middle"
            if shown < len(values) and index in (0, len(values) - 1):
                anchor = "start" if index == 0 else "end"
            elements.append(f'<text x="{x:.2f}" y="224" text-anchor="{anchor}">{_text(labels[index])}</text>')
    return (f'<figure>{caption}<svg viewBox="0 0 1200 240" role="img" aria-label="{_text(title)}">'
            + "".join(elements) + "</svg></figure>")


def _calendar(daily):
    if daily.empty:
        return "<p>n/a</p>"
    first, last = (daily.index[index].tz_localize(None).to_period("M") for index in (0, -1))
    days = {row.Index.date(): (row.trades, row.net) for row in daily.itertuples()}
    output = []
    grid = calendar.Calendar()
    for year in range(first.year, last.year + 1):
        year_total = _sum(daily.loc[daily.index.year == year, "net"])
        output.append(f"<h2>{year} total {_colored(year_total)}</h2><div class=\"calendar\">")
        for month in range(1, 13):
            period = pd.Period(year=year, month=month, freq="M")
            if not first <= period <= last:
                continue
            monthly = daily.loc[(daily.index.year == year) & (daily.index.month == month)]
            output.append(f'<article class="month"><header><strong>{calendar.month_name[month]} {year}</strong>'
                          f' · {_colored(_sum(monthly["net"]))} · {monthly["trades"].sum():,} trades</header>'
                          '<div class="week">')
            output.extend(f"<small>{label}</small>" for label in calendar.day_abbr)
            for date in grid.itermonthdates(year, month):
                if date.month != month:
                    output.append("<div></div>")
                    continue
                count, net = days.get(date, (0, None))
                css = _sign(net) if net is not None else ""
                details = _fmt(net) if count else ""
                output.append(f'<div class="day {css}"><strong>{date.day}</strong>'
                              f'<span>{count:,} trades</span><span>{details}</span></div>')
            output.append("</div></article>")
        output.append("</div>")
    return "".join(output)


def _daily_table(daily):
    return _table(("Date", "Trades", "Net P&L", "Cumulative"), (
        (row.Index.date(), row.trades, row.net, row.cumulative) for row in daily.itertuples()
    ), signed=(2, 3))


def _bucket_chart(title, trades, keys, bins, labels):
    values = trades.groupby(keys)["net_pnl"].agg(_sum).reindex(bins, fill_value=0)
    return _chart(title, values if trades["net_pnl"].notna().any() and keys.notna().any() else [], labels=labels)


def _time_day(trades):
    hour = trades["entered"].dt.hour
    weekday = trades["entered"].dt.dayofweek
    duration = pd.cut(trades["hold"], [-np.inf, 1, 4, 12, 24, 72, np.inf], labels=False)
    return "".join((
        "<p>Times in UTC · Hour and weekday use entry time.</p>",
        _bucket_chart("Net P&L by entry hour", trades, hour, range(24), [f"{i:02d}:00" for i in range(24)]),
        _bucket_chart("Net P&L by weekday", trades, weekday, range(7), list(calendar.day_abbr)),
        _bucket_chart("Net P&L by hold duration", trades, duration, range(len(_HOLD_BUCKETS)), _HOLD_BUCKETS),
    ))


def _distributions(trades):
    pnl = trades["net_pnl"].dropna().to_numpy()
    counts, labels = [], []
    if len(pnl):
        # A single bin is sufficient when all observed trade P&L values match.
        if pnl.min() == pnl.max():
            counts, labels = [len(pnl)], [_fmt(pnl[0])]
        else:
            counts, edges = np.histogram(pnl, bins=min(24, math.ceil(math.sqrt(len(pnl)))))
            labels = [f"{_fmt(left)} to {_fmt(right)}" for left, right in zip(edges, edges[1:])]
    rows = []
    for reason, group in trades.groupby("exit_reason"):
        group_pnl = group["net_pnl"]
        win_rate = _divide((group_pnl > 0).sum(), len(group)) if group_pnl.notna().all() else None
        rows.append((reason or None, len(group), _fmt(win_rate, "percent"),
                     _sum(group_pnl), group_pnl.mean(skipna=False)))
    return (_chart("Trades by net P&L", counts, labels=labels, unit="count")
            + "<h2>Exit reasons</h2>"
            + _table(("Exit reason", "Trades", "Win rate", "Net P&L", "Avg P&L"), rows, signed=(3, 4)))


def _risk(trades):
    pnl = trades["net_pnl"]
    risk = pd.Series(np.nan, index=trades.index)
    if {"risk_per_unit", "qty"}.issubset(trades.columns):
        risk = trades["risk_per_unit"] * trades["qty"]
    valid = (risk > 0) & np.isfinite(risk) & pnl.notna()
    multiples = (pnl[valid] / risk[valid]).replace([np.inf, -np.inf], np.nan).dropna()
    counts = pd.cut(multiples, [-np.inf, -3, -2, -1, 0, 1, 2, 3, 5, np.inf],
                    labels=_R_BUCKETS).value_counts(sort=False)
    covered = multiples.index
    pooled = _divide(_sum(pnl.loc[covered]), _sum(risk.loc[covered]))
    excursions = []
    for label in ("MFE", "MAE"):
        field = next((column for column in trades if column.lower() == label.lower()), None)
        if field is None:
            excursions.append(f"<p>{label} · not computed</p>")
        else:
            excursions.append(f"<h2>{label}</h2>" + _table(("Entry time", label),
                              ((entry, _number(value)) for entry, value in
                               zip(trades["entry_time"], trades[field])), signed=(1,)))
    return "".join((
        f"<p>R analysis based on {len(multiples):,} of {len(trades):,} trades</p>",
        _cards("", (
            ("Expectancy R", multiples.mean(), "Average R across covered trades", "ratio"),
            ("Avg win R", multiples[multiples > 0].mean(), "Winning covered trades", "ratio"),
            ("Avg loss R", multiples[multiples < 0].mean(), "Losing covered trades", "ratio"),
            ("Pooled R", pooled, "Covered net P&L / total covered risk", "ratio"),
        )),
        _chart("Trades by R multiple", counts if not multiples.empty else [], labels=_R_BUCKETS, unit="count"),
        *excursions,
    ))


def _trade_table(trades, limit=None, fields=_LOG_FIELDS, headers=_LOG_HEADERS):
    rows = trades.reindex(columns=fields)
    if limit is not None:
        rows = rows.head(limit)
    def render(row, index, value):
        field = fields[index]
        if field in ("gross_pnl", "costs", "net_pnl", "unrealised_pnl"):
            return _colored(value)
        if field in ("entry_price", "exit_price", "qty"):
            return _fmt(value, "ratio" if field == "qty" else "number")
        return _text(None if value == "" else value)

    return _table(headers, rows.itertuples(index=False, name=None), render=render)


def _trade_log(closed, opened, test_trades):
    open_fields = ("entry_time", "side", "entry_price", "qty", "unrealised_pnl", "split")
    open_headers = ("Entry time", "Side", "Entry", "Qty", "Unrealised P&L", "Split")
    content = ["<h2>Closed trades</h2>", _trade_table(closed, 500)]
    if test_trades is not None:
        content.extend(("<h2>Closed test trades</h2>", _trade_table(test_trades, 500)))
    content.extend(("<h2>Open positions</h2>", _trade_table(opened, fields=open_fields, headers=open_headers)))
    return "".join(content)


_RESULT_METRICS = {
    "n_trades": ("Trades", "count"), "net_pnl": ("Net P&L", "number"),
    "expectancy": ("Expectancy", "number"), "win_rate": ("Win rate", "percent"),
    "profit_factor": ("Profit factor", "ratio"), "max_drawdown_depth": ("Max drawdown depth", "number"),
}


def _metric_unit(name):
    if name in _RESULT_METRICS:
        return _RESULT_METRICS[name][1]
    if name.endswith(("_pct", "_rate")):
        return "percent"
    if "trades" in name or name.startswith("n_") or name.endswith(("_streak", "_count")):
        return "count"
    if name in ("sharpe", "sortino", "calmar", "expectancy_r", "payoff_ratio", "recovery_factor"):
        return "ratio"
    return "number"


def _change_cell(value, unit, direction=1):
    value = _number(value)
    css = _sign(direction * value) if value is not None else ""
    prefix = "+" if value is not None and value > 0 else ""
    return f'<span class="{css}">{prefix}{_fmt(value, unit)}</span>'


def _improvements(improvement, test_open):
    if improvement is None:
        return "<p>No improvement run yet</p>"
    summaries, cards = [], []
    for item in improvement["hypotheses"]:
        change = _text(item["change_text"]) if "change_text" in item else "CHANGED: " + _text(item["diff"])
        verdict = item["verdict"]
        deltas = item.get("deltas", {})
        split_names = ("train", "validation", "test") if test_open or "test" in deltas else ("train", "validation")
        summary_values = {}
        rows = []
        for split in split_names:
            comparison = item["splits"].get(split)
            if comparison is None:
                continue
            summary_values[split] = {}
            for metric in _RESULT_METRICS:
                old, new = (comparison[side].get(metric) for side in ("baseline", "candidate"))
                delta = (deltas[split].get(metric) if split in deltas else
                         None if old is None or new is None else new - old)
                summary_values[split][metric] = delta
                rows.append((split.title(), metric, old, new, delta))

        def result_cell(row, index, value):
            label, unit = _RESULT_METRICS[row[1]]
            if index == 4:
                return _change_cell(value, unit, -1 if row[1] == "max_drawdown_depth" else 1)
            if index >= 2:
                return _fmt(value, unit)
            return _text(label if index == 1 else value)

        train, validation = (summary_values.get(split, {}) for split in ("train", "validation"))
        summaries.append((item["id"], change, train.get("net_pnl"), validation.get("net_pnl"),
                          validation.get("expectancy"), verdict))
        cards.append(f'<article class="card"><h3>{change}</h3>')
        cards.extend(f'<p>{_text(item[field])}</p>' for field in ("unchanged_text", "why_text") if field in item)
        cards.append(_table(("Split", "Metric", "Baseline", "Candidate", "Change"), rows, render=result_cell))
        if "paired_diff" in item:
            paired = item["paired_diff"]
            mean, lower, upper = (_fmt(paired[key], "ratio") for key in ("mean", "ci_low", "ci_high"))
            cards.append(f'<p>Paired out-of-sample difference: {mean} R. '
                         f'Confidence interval: {lower} to {upper} R. Pairs: {_fmt(paired["n"], "count")}.</p>')
        if item.get("gates"):
            cards.append("<ul>")
            for gate in item["gates"]:
                mark, css, status = ("&#10003;", "positive", "Passed") if gate["passed"] else (
                    "&#10007;", "negative", "Failed")
                cards.append(f'<li><span class="{css}" aria-label="{status}">{mark}</span> '
                             f'<strong>{_text(gate["name"])}</strong> {_text(gate["detail"])}</li>')
            cards.append("</ul>")
        cards.append(f'<p><strong>{_text(item.get("verdict_text", verdict))}</strong></p></article>')

    def summary_cell(row, index, value):
        if index == 1:
            return value
        if 2 <= index <= 4:
            return _change_cell(value, "number")
        if index == 5:
            css = value.lower() if value in ("ACCEPT", "REJECT", "INCONCLUSIVE") else ""
            return f'<span class="verdict {css}">{_text(value)}</span>'
        return _text(value)

    output = []
    if summaries:
        output.append(_table(("ID", "Change", "Train net P&L change", "Validation net P&L change",
                              "Validation expectancy change", "Verdict"), summaries, render=summary_cell))
    else:
        output.append(f'<p>{_text(improvement.get("summary_text", improvement.get("headline")))}</p>')
    output.extend(cards)
    if "strategy_after_text" in improvement:
        output.append(f'<p>{_text(improvement["strategy_after_text"])}</p>')
    return "".join(output)


def _zero_costs(config, ledger):
    rates = [value for key, value in config.items() if key.endswith("_rate") or key == "slippage_value"]
    return ((bool(rates) and all(_number(value) == 0 for value in rates))
            or any(row["field"] == "costs.warning" and str(row["value"]).startswith("COSTS ARE ZERO")
                   for row in ledger))


def mean_r_card(label, intervals):
    headline = intervals["block"]
    return (f'<article class="card"><h3>{escape(label)} · Mean R with 95% CI</h3>'
            f'<p>{_fmt(headline["mean"])} [{_fmt(headline["ci_low"])}, {_fmt(headline["ci_high"])}]</p>'
            f'<p>{escape(intervals["verdict"])} · {headline["n"]} closed trades with net R</p></article>')


def write_dashboard(run_dir):
    metrics = _read(run_dir / "metrics.json")
    config = _read(run_dir / "run_config.json", {})
    ledger = _read(run_dir / "assumptions.json")
    improvement = _read(run_dir / "improvement.json")
    test_open = _test_open(run_dir)
    pooled_splits = ("train", "validation")
    visible_splits = (*pooled_splits, "test") if test_open else pooled_splits
    closed, opened = _load_trades(run_dir, visible_splits)
    test_trades = closed.loc[closed["split"].eq("test")] if test_open else None
    pooled = closed.loc[closed["split"].isin(pooled_splits)]
    ordered = pooled.sort_values(["exited", "entered"], kind="stable")
    daily = _daily(ordered)
    cumulative = ordered["net_pnl"].cumsum(skipna=False).to_numpy()
    capital = config.get("initial_capital", next(
        (row["value"] for row in ledger if row["field"] == "initial_capital"), None
    ))
    depths, drawdown_pct = _drawdown(cumulative, _number(capital))
    dates = daily.index.strftime("%Y-%m-%d").tolist()

    top = []
    if metrics.get("funding_modelled", config.get("funding_modelled")) is False:
        top.append('<div class="banner">FUNDING NOT MODELLED</div>')
    if _zero_costs(config, ledger):
        top.append('<div class="banner">COSTS ARE ZERO</div>')
    if improvement is not None:
        top.append(f'<h1 class="headline">{_text(improvement.get("summary_text", improvement.get("headline")))}</h1>')

    overview = "<h1>Train and validation overview</h1>"
    intervals = _read(run_dir / "mean_r.json", {})
    if "validation" in intervals:
        overview += mean_r_card("Validation baseline", intervals["validation"])
    if test_open:
        if "test" in intervals:
            overview += mean_r_card("Test baseline", intervals["test"])
        test_metrics = metrics.get("test", {})
        overview += "<h2>Test split metrics</h2>" + _table(("Metric", "Value"), (
            (name, _fmt(_metric(test_metrics, name), _metric_unit(name)))
            for name in test_metrics if name != "open_trades"
        ))
    else:
        overview += '<article class="card"><strong>Test split sealed</strong></article>'
    overview += _overview(ordered, daily, cumulative, depths, drawdown_pct, metrics)
    line = np.r_[0, cumulative] if len(cumulative) and np.isfinite(cumulative).all() else []
    drawdown = np.r_[0, -depths] if len(depths) else []
    panels = {
        "overview": overview,
        "equity": (
            _chart("Cumulative net P&L", line, "line", range(len(line)))
            + _chart("Drawdown", drawdown, "area", range(len(drawdown)))
            + _chart("Daily net P&L", daily["net"], labels=dates)
        ),
        "calendar": _calendar(daily),
        "daily": _daily_table(daily),
        "time": _time_day(ordered),
        "distributions": _distributions(ordered),
        "risk": _risk(ordered),
        "trades": _trade_log(pooled, opened, test_trades),
        "improvements": _improvements(improvement, test_open),
        "import-strategy": (
            '<h2>Backtest a strategy written in English</h2>'
            '<p>Start <code>engine-publication\\Open Strategy Import.cmd</code> on this computer. '
            'Paste your rules or upload a text file below. The new run produces its own downloadable journal.</p>'
            '<p><a href="http://127.0.0.1:8537/?view=english" target="_blank" rel="noopener">'
            'Open the local importer in a separate tab</a></p>'
            '<iframe id="strategy-import-app" title="English strategy importer" '
            'data-src="http://127.0.0.1:8537/?view=english&amp;embed=true" '
            'style="width:100%;height:80vh;border:1px solid #d9dce2"></iframe>'
        ),
        "assumptions": _table(("Field", "Value", "Source"), (
            (row["field"], _fmt(row["value"]) if row["field"] == "initial_capital" else row["value"], row["source"])
            for row in sorted(ledger, key=lambda row: row["source"] != "user_stated")
        )),
    }
    buttons, sections = [], []
    for key, label in _TABS.items():
        selected = key == "overview"
        buttons.append(f'<button id="tab-{key}" role="tab" aria-controls="{key}" '
                       f'aria-selected="{str(selected).lower()}">{_text(label)}</button>')
        hidden = "" if selected else " hidden"
        sections.append(f'<section id="{key}" role="tabpanel" aria-labelledby="tab-{key}"{hidden}>'
                        f'{panels[key]}</section>')
    html = (
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<title>Backtest dashboard</title><style>{_STYLE}</style></head><body><main>'
        + "".join(top) + '<nav role="tablist" aria-label="Report sections">' + "".join(buttons)
        + "</nav>" + "".join(sections) + f"</main><script>{_SWITCH_TABS}</script></body></html>\n"
    )
    (run_dir / "report.html").write_text(html, encoding="utf-8")
