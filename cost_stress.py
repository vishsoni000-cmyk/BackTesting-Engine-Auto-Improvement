"""Reprice a journal's completed trades at fixed taker fees per side."""
import argparse
import json
import math
import re
from html import escape
from pathlib import Path


def cost_stress(trades, configured_bps, headline):
    turnover, gross, risk = [], [], []
    for trade in trades:
        # Older journals use buy/sell as the entry/exit fields for either side.
        entry = trade["entry_price"] if "entry_price" in trade else trade["buy"]
        exit_price = trade["exit_price"] if "exit_price" in trade else trade["sell"]
        qty = trade["qty"]
        turnover.append(qty * entry + qty * exit_price)
        gross.append(trade["gross"])
        stop = trade.get("stop")
        risk.append(qty * abs(entry - stop) if stop is not None else None)

    total_turnover = math.fsum(turnover)
    break_even = math.fsum(gross) / total_turnover * 10000 if total_turnover else None
    levels = {0, 2, 5, 10, 20}
    if configured_bps is not None:
        levels.add(configured_bps)
    rows = []
    for bps in sorted(levels):
        nets = [pnl - bps / 10000 * value for pnl, value in zip(gross, turnover)]
        total = math.fsum(nets)
        if bps == configured_bps and not math.isclose(total, headline, rel_tol=0, abs_tol=0.01):
            raise AssertionError(f"Cost stress at {bps:g} bps gives {total}, headline closed net is {headline}")
        gains = math.fsum(n for n in nets if n > 0)
        losses = -math.fsum(n for n in nets if n < 0)
        multiples = [n / r for n, r in zip(nets, risk) if r and math.isfinite(r)]
        rows.append({
            "Fee (bps per side)": bps, "Closed net P&L": total,
            "Profit factor": gains / losses if losses else ("∞" if gains else None),
            "Expectancy per trade": total / len(nets) if nets else None,
            "Expectancy in R": math.fsum(multiples) / len(multiples) if multiples else None,
            "Win %": 100 * sum(n > 0 for n in nets) / len(nets) if nets else None,
        })
    return {"rows": rows, "break_even_bps": break_even}


def with_cost_stress(run):
    account = dict(run["metrics"]["Account"])
    account.setdefault("Funding P&L", "funding: not modeled")
    fee = run.get("execution", {}).get("taker_fee_bps")
    stress = cost_stress(run["trades"], fee, account["Closed net P&L"])
    threshold = stress["break_even_bps"]
    review = list(run["review"])
    if fee is not None and threshold is not None and threshold < fee:
        sentence = f"Edge disappears above {threshold:.2f} bps per side; configured fee is {fee:g} bps."
        if sentence not in review:
            review.append(sentence)
    return {**run, "metrics": {**run["metrics"], "Account": account}, "cost_stress": stress, "review": review}


def mean(values):
    samples = [v for v in values if v is not None]
    return math.fsum(samples) / len(samples) if samples else None


def payoff(values):
    win = mean(v for v in values if v is not None and v > 0)
    loss = mean(v for v in values if v is not None and v < 0)
    return win / abs(loss) if win is not None and loss is not None else None


def classify_exit(trade):
    entry = trade.get("entry_price", trade.get("buy"))
    base = trade["qty"] * entry
    move = 100 * trade["gross"] / base if base else None
    for name, field, sign in (("Stop", "stop", -1), ("Target", "target", 1)):
        level = trade.get(field)
        if level is None or not entry or move is None or sign * move <= 0:
            continue
        planned = abs(entry - level) / entry * 100
        if sign * move >= 0.75 * planned:
            return name, planned, move
    return "Other", None, move


ACCOUNT_NOTE = ("The engine reports Mean gross exit / MFE % and Losses within 1R % as defined. "
                "Mean gross exit / MFE % has no meaningful definition and should be ignored. "
                "A Losses within 1R % value of 0 means every loser exceeded the planned 1R.")


def execution_realism(trades):
    groups = {"Stop": [], "Target": [], "Other": []}
    for trade in trades:
        name, planned, move = classify_exit(trade)
        groups[name].append((planned, move))
    rows, notes = [], []
    for name, group in groups.items():
        planned = mean(p for p, _ in group)
        moves = [m for _, m in group if m is not None]
        realized = mean(moves)
        delta = abs(realized) - planned if planned is not None else None
        relative = 100 * delta / planned if planned else None
        rows.append({"Exit type": name, "Count": len(group), "Mean planned distance %": planned,
                     "Mean gross move %": realized, "Min gross move %": min(moves, default=None),
                     "Max gross move %": max(moves, default=None), "Distance difference (pp)": delta,
                     "Relative difference %": relative})
        if name == "Stop" and relative is not None and relative > 10:
            notes.append(f"Planned stop {planned:.2f}% was realised at {abs(realized):.2f}% "
                         f"(+{relative:.2f}%); stops fill after the close-confirmed trigger, "
                         "so realised risk is larger than planned.")

    nets = [t["net"] for t in trades]
    ratio = payoff(nets)
    breakeven = 100 / (1 + ratio) if ratio is not None else None
    win_rate = 100 * sum(n > 0 for n in nets) / len(nets) if nets else None
    if breakeven is not None and win_rate < breakeven:
        notes.append(f"Break-even win rate is {breakeven:.2f}% at the realised payoff of "
                     f"{ratio:.2f}; actual is {win_rate:.2f}%.")
    met = mean(t["R"] >= t["planned_R"] for t in trades
               if t.get("R") is not None and t.get("planned_R") is not None)
    metrics = {"Realized payoff in USDT": ratio, "Realized payoff in R": payoff([t.get("R") for t in trades]),
               "Planned R:R": mean(t.get("planned_R") for t in trades), "Break-even win %": breakeven,
               "Actual win %": win_rate, "Realized R met plan %": 100 * met if met is not None else None}
    return rows, metrics, [*notes, ACCOUNT_NOTE]


def display(value):
    if value is None:
        return "—"
    return f"{value:,.3f}".rstrip("0").rstrip(".") if isinstance(value, float) else escape(str(value))


def html_table(rows):
    headings = "".join(f'<th scope="col">{escape(k)}</th>' for k in rows[0])
    body = "".join("<tr>" + "".join(f"<td>{display(v)}</td>" for v in row.values()) + "</tr>"
                   for row in rows)
    return f"<table><thead><tr>{headings}</tr></thead><tbody>{body}</tbody></table>"


def report_template(run):
    rows, metrics, notes = execution_realism(run["trades"])
    stress = with_cost_stress(run)["cost_stress"]
    cards = []
    for label, value in metrics.items():
        tip = ' title="Cost-adjusted: R is net of fees and slippage."' if label == "Realized R met plan %" else ""
        cards.append(f'<div{tip}><small>{escape(label)}</small><b style="text-align:right">{display(value)}</b></div>')
    items = "".join(f"<li>{escape(note)}</li>" for note in notes)
    return (f'<template class="plus-overview"><section><h2>Cost stress</h2>{html_table(stress["rows"])}'
            f'<p>Break-even fee: {display(stress["break_even_bps"])} bps per side</p></section>'
            f'<section id="plus-exec-realism"><h2>Execution realism</h2>{html_table(rows)}'
            '<p>Gross moves are signed. Differences compare the mean realized distance with the mean '
            'planned distance. Other exits have no matching planned level.</p>'
            f'<h3>Payoff</h3><div class="cards">{"".join(cards)}</div>'
            f'<h3>Critic notes</h3><ul>{items}</ul></section><p>{escape(ACCOUNT_NOTE)}</p></template>')


# Overview is rebuilt on tab and run changes. Observe only its direct children.
OVERVIEW_SCRIPT = """
<script>
(() => {
  const article = document.querySelector('article');
  const templates = document.querySelectorAll('template.plus-overview');
  function attach() {
    const sections = Array.from(article.children);
    const find = title => sections.find(s => s.querySelector('h2')?.textContent === title);
    const account = find('Account');
    if (!account || article.querySelector('#plus-exec-realism')) return;
    const template = templates[document.querySelector('#run').selectedIndex];
    const [fallback, realism, note] = template.content.cloneNode(true).children;
    let stress = find('Cost stress');
    if (!stress) {
      stress = fallback;
      article.insertBefore(stress, find('Reading the figures') || null);
    }
    stress.after(realism);
    account.append(note);
  }
  attach();
  new MutationObserver(attach).observe(article, {childList: true});
})();
</script>
"""


def write_report(source, output):
    if source.resolve() == output.resolve() or (output.exists() and source.samefile(output)):
        raise ValueError("Choose an output file separate from the input journal.")
    html = source.read_bytes().decode("utf-8")
    marker = re.search(r"<script>\s*const runs=\s*", html)
    if marker is None:
        raise ValueError("Missing journal runs")
    runs, _ = json.JSONDecoder().raw_decode(html, marker.end())
    insert = html.lower().rfind("</script>") + len("</script>")
    extra = "".join(report_template(run) for run in runs) + OVERVIEW_SCRIPT
    output.write_bytes((html[:insert] + extra + html[insert:]).encode("utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    args = parser.parse_args()
    if args.output is None:
        out = Path(__file__).resolve().parent / "runs" / "latest"
        out.mkdir(parents=True, exist_ok=True)
        args.output = out / (args.source.stem + "-cost-stress.html")
    output = args.output
    write_report(args.source, output)
