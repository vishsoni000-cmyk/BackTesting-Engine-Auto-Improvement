"""Reprice a journal's completed trades at fixed taker fees per side."""
import math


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
        review.append(f"Edge disappears above {threshold:.2f} bps per side; configured fee is {fee:g} bps.")
    return {**run, "metrics": {**run["metrics"], "Account": account}, "cost_stress": stress, "review": review}
