"""Publish the BTCUSDT hourly close-confirmed channel case from the archived candles."""
from argparse import ArgumentParser
from pathlib import Path

from .run import history
from autobacktest.channel_prompt import ChannelBreakout
from autobacktest.file_import import normalize
from autobacktest.fvg_replay import replay_signals_both
from autobacktest.journal import check_sample, write_journal
from autobacktest.rule_strategy import timeframe_bars


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    strategy = ChannelBreakout(lookback=48, ema=200, minutes=60, stop=1.5, target=3)
    bars = timeframe_bars(normalize(history("BTCUSDT", 15)), strategy.minutes)
    check_sample(bars.timestamp)
    result = replay_signals_both(bars, strategy, strategy.signals(bars), 10000, 10, 5)
    write_journal(args.report, [("BTCUSDT", result)])


if __name__ == "__main__":
    main()
