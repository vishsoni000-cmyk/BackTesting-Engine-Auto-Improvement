from importlib import import_module

import pytest


journal_costs = import_module("engine-publication.src.autobacktest.cost_stress")


@pytest.fixture
def trades():
    return [
        dict(qty=2, entry_price=100, exit_price=110, stop=95, gross=20),
        dict(qty=1, entry_price=80, exit_price=84, stop=82, gross=-4),  # short
        dict(qty=3, entry_price=50, exit_price=50, stop=49, gross=0),
    ]


def test_three_closed_trades(trades):
    stress = journal_costs.cost_stress(trades, 10, 15.116)
    # Turnovers = 2*(100+110), 1*(80+84), 3*(50+50) = 420, 164, 300.
    # At 10 bps, nets = 20-.420, -4-.164, 0-.300. Initial risks = 10, 2, 3.
    assert stress["break_even_bps"] == pytest.approx(16 / 884 * 10000)
    assert [r["Fee (bps per side)"] for r in stress["rows"]] == [0, 2, 5, 10, 20]
    row = stress["rows"][3]
    assert row["Closed net P&L"] == pytest.approx(15.116)
    assert row["Profit factor"] == pytest.approx(19.58 / 4.464)
    assert row["Expectancy per trade"] == pytest.approx(15.116 / 3)
    assert row["Expectancy in R"] == pytest.approx((19.58 / 10 - 4.164 / 2 - .3 / 3) / 3)
    assert row["Win %"] == pytest.approx(100 / 3)


def test_configured_row_reconciles_to_headline(trades):
    # Independently booked fees at 7.5 bps = .315 + .123 + .225.
    headline = 19.685 - 4.123 - .225
    account = {"Closed net P&L": headline, "Open net P&L": 19}
    run = dict(trades=trades, metrics={"Account": account}, execution={"taker_fee_bps": 7.5}, review=[])
    report = journal_costs.with_cost_stress(run)
    configured = next(r for r in report["cost_stress"]["rows"] if r["Fee (bps per side)"] == 7.5)
    assert configured["Closed net P&L"] == pytest.approx(report["metrics"]["Account"]["Closed net P&L"], abs=.01)
    assert report["metrics"]["Account"]["Funding P&L"] == "funding: not modeled"
    assert report["review"] == []
    account["Closed net P&L"] += .011
    with pytest.raises(AssertionError, match="headline"):
        journal_costs.with_cost_stress(run)


def test_critic_above_break_even_and_recorded_funding(trades):
    account = {"Closed net P&L": 16 - .02 * 884, "Funding P&L": -1.25}
    run = dict(trades=trades, metrics={"Account": account}, execution={"taker_fee_bps": 200}, review=[])
    report = journal_costs.with_cost_stress(run)
    assert report["metrics"]["Account"]["Funding P&L"] == -1.25
    assert report["review"] == ["Edge disappears above 181.00 bps per side; configured fee is 200 bps."]
