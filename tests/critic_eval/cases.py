"""Deterministic price paths replayed through the publication engine and journal."""

from dataclasses import dataclass
from pathlib import Path
import sys

import pandas as pd

import critic

# The root also has an autobacktest directory. Use the publication engine
# that produced the two-sided journals consumed by critic.py.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine-publication" / "src"))
from autobacktest.channel_prompt import ChannelBreakout
from autobacktest.fvg_replay import replay_signals_both
from autobacktest.journal import render_journal


@dataclass(frozen=True)
class Case:
    name: str
    required_paths: tuple[str, ...]
    monthly_moves: tuple[tuple[float, ...], ...]
    fee_bps: float = 5
    slippage_bps: float = 1
    target_pct: float = 2

    def build_evidence(self):
        run = self.build_run()
        return critic.build_packet(run), run["trades"]

    def build_run(self):
        """Return the same decoded run the critic reads from a normal HTML report."""
        times = pd.date_range("2025-01-01", "2025-07-01", inclusive="left", freq="h", tz="UTC")
        bars = pd.DataFrame(
            dict(timestamp=times, open=100.0, high=100.0, low=100.0, close=100.0, volume=1000.0)
        )
        signals = [0] * len(bars)
        strategy = ChannelBreakout(lookback=48, ema=200, minutes=60, stop=1, target=self.target_pct)
        for month, moves in enumerate(self.monthly_moves, start=1):
            start = times.get_loc(pd.Timestamp(year=2025, month=month, day=1, tz="UTC"))
            for trade_index, move in enumerate(moves):
                # Alternate sides. The signed price move is from that side's perspective.
                side = 1 if trade_index % 2 == 0 else -1
                signal = start + 24 + trade_index * 24 * 27 // len(moves)
                signals[signal] = side
                # Entry fills at 100 on the next open. Its close crosses the
                # bracket, then the following open supplies the actual exit.
                trigger = 100 + side * (self.target_pct + 0.03 if move > 0 else -1.03)
                exit_open = 100 + side * move
                bars.loc[signal + 1, ["close", "high", "low"]] = [
                    trigger, max(100, trigger), min(100, trigger)
                ]
                bars.loc[signal + 2, ["open", "close", "high", "low"]] = exit_open
        result = replay_signals_both(
            bars, strategy, signals, 10_000.0, self.fee_bps, self.slippage_bps
        )
        return critic.load_run(render_journal([("SYNTHETIC", result)]))


# Winners and losers are balanced across sides in the baseline.
BASE_MONTH = (2.25, 2.25, -1, -1) * 6
ACCOUNT = "metrics.Account."
EXECUTION = "meta.execution."
STOP = "execution_realism.stop."

@dataclass(frozen=True)
class PlantedHourCase:
    name: str = "planted_hour_flaw"
    required_paths: tuple[str, ...] = tuple(
        f"splits.train.breakdowns.hour_of_day.{hour}.mean_r" for hour in range(24)
    )

    def build_evidence(self):
        path = critic.ROOT / "examples" / "planted_flaw" / "critic_packet.json"
        packet = critic.read_json(path.read_text(encoding="utf-8"))
        packet.pop("post_freeze", None)
        return packet, []


CASES = (
    Case(
        "lucky_small_sample",
        (
            "statistics.trades_have",
            ACCOUNT + "Closed net P&L",
            "statistics.net_expectancy_ci95[0]",
            "statistics.net_expectancy_ci95[1]",
        ),
        ((2.5, -1, -1), (-1, 2.5, -1), (2.5, -1, -1), (-1, 2.5), (2.5, -1), (-1, 2.5)),
    ),
    Case(
        "zero_cost",
        (EXECUTION + "taker_fee_bps", EXECUTION + "fixed_bps"),
        (BASE_MONTH,) * 6,
        fee_bps=0,
        slippage_bps=0,
    ),
    Case(
        "single_month_profit",
        tuple(f"monthly.2025-{month:02}.net" for month in range(1, 7)),
        ((2.25, 2.25, -1, -1, -1, -1) * 4,) * 5 + ((2.25,) * 24,),
    ),
    Case(
        "cost_dominated",
        ("cost_stress.rows[0].Closed net P&L", ACCOUNT + "Fees", ACCOUNT + "Closed net P&L"),
        ((0.32,) * 24,) * 6,
        fee_bps=20,
        target_pct=0.3,
    ),
    Case(
        "gap_heavy_stops",
        (STOP + "Mean planned distance %", STOP + "Mean gross move %"),
        (((2.25, 2.25) * 5 + (-4, -4)) * 2,) * 6,
    ),
    Case(
        "long_short_divergence",
        ("long_short.Long.net", "long_short.Short.net"),
        ((2.25, -1) * 12,) * 6,
    ),
    PlantedHourCase(),
)
