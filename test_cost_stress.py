import cost_stress as journal_costs

import pytest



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


@pytest.fixture
def mixed_exits():
    return [
        dict(direction="Long", qty=2, entry_price=100, exit_price=94, stop=96, target=108,
             gross=-12, net=-13, R=-1.625, planned_R=2),
        dict(direction="Short", qty=1, entry_price=100, exit_price=93, stop=104, target=94,
             gross=7, net=6, R=1.5, planned_R=1.5),
        dict(direction="Long", qty=1, entry_price=100, exit_price=101, stop=96, target=108,
             gross=1, net=.5, R=.125, planned_R=2),
        dict(direction="Short", qty=1, entry_price=100, exit_price=104, stop=104, target=92,
             gross=-4, net=-5, R=-1.25, planned_R=2),
    ]


def test_four_trade_execution_realism(mixed_exits):
    (stop, target, other), payoff, notes = journal_costs.execution_realism(mixed_exits)
    # Stop moves = -12/200 and -4/100, i.e. -6% and -4%. Mean distance 5 vs 4.
    assert list(stop.values()) == ["Stop", 2, 4, -5, -6, -4, 1, 25]
    # Short target moved 7% with 6% planned: 1 pp or 100/6 percent over plan.
    assert list(target.values()) == ["Target", 1, 6, 7, 7, 7, 1, pytest.approx(100 / 6)]
    assert list(other.values()) == ["Other", 1, None, 1, 1, 1, None, None]
    # Mean wins/losses = 3.25/9 USDT and .8125/1.4375 R. One of four met plan.
    assert payoff == pytest.approx({
        "Realized payoff in USDT": 3.25 / 9, "Realized payoff in R": .8125 / 1.4375,
        "Planned R:R": 7.5 / 4, "Break-even win %": 100 / (1 + 3.25 / 9),
        "Actual win %": 50, "Realized R met plan %": 25,
    })
    assert notes[0].startswith("Planned stop 4.00% was realised at 5.00% (+25.00%)")
    assert notes[1].startswith("Break-even win rate is 73.47%")
    assert notes[2] == journal_costs.ACCOUNT_NOTE


def test_short_move_sign_and_inclusive_threshold(mixed_exits):
    short_loss = mixed_exits[-1]
    # A 3-point adverse move at 100 is -3%, exactly 75% of the 4% stop.
    assert journal_costs.classify_exit(dict(short_loss, exit_price=103, gross=-3)) == ("Stop", 4, -3)
    assert journal_costs.classify_exit(mixed_exits[1]) == ("Target", 6, 7)


def test_empty_execution_realism():
    rows, metrics, notes = journal_costs.execution_realism([])
    assert all(row["Count"] == 0 for row in rows)
    assert all(value is None for row in rows for value in list(row.values())[2:])
    assert all(value is None for value in metrics.values())
    assert notes == [journal_costs.ACCOUNT_NOTE]
    assert "<td>—</td>" in journal_costs.html_table(rows)
