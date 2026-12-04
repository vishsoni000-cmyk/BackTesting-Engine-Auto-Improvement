"""Deterministic spot backtest execution with conservative fill timing."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from autobacktest.execution import ExecutionConfig, FILL_COLUMNS
from autobacktest.error_memory import ErrorMemory
from autobacktest.ohlcv import validate_ohlcv
from autobacktest.strategies import Strategy


class LookaheadError(ValueError):
    """A strategy changed an earlier target when given later candles."""


def _lookahead_error(frame, bar):
    return LookaheadError(f"Signal mismatch at bar {bar} ({frame.timestamp.iat[bar]})")


def _check_signal_prefixes(frame, strategy, signals, lengths):
    first_difference = len(frame)
    for n in lengths:
        expected = signals.iloc[:n]
        actual = strategy.generate_signals(frame.iloc[:n])
        if not isinstance(actual, pd.Series):
            first_difference = 0
            continue
        common = min(n, len(actual))
        observed = actual.iloc[:common].reset_index(drop=True)
        matches = observed.eq(expected.iloc[:common].reset_index(drop=True)).fillna(False)
        matches &= actual.index[:common] == expected.index[:common]
        differences = np.flatnonzero(~matches)
        if len(differences):
            first_difference = min(first_difference, int(differences[0]))
        elif len(actual) != n:
            first_difference = min(first_difference, common)
    if first_difference < len(frame):
        raise _lookahead_error(frame, first_difference)


@dataclass(frozen=True)
class BacktestResult:
    """Results from one long/flat spot simulation."""

    equity_curve: pd.DataFrame
    trades: pd.DataFrame
    initial_cash: float
    final_cash: float
    final_equity: float
    total_return_pct: float
    journal: dict | None = None


class BacktestEngine:
    """Execute target-position signals at the following candle's open.

    The MVP supports spot long/flat positions, no leverage, and all available
    cash allocation. Buy and sell fills include adverse slippage and fees.
    Open positions are marked to the final close, not forcibly liquidated.
    """

    def __init__(
        self,
        initial_cash: float = 10_000.0,
        fee_rate: float = 0.001,
        slippage_rate: float = 0.0005,
        error_memory: ErrorMemory | None = None,
        *, diagnostic: bool = False, execution: ExecutionConfig | None = None,
    ) -> None:
        if not np.isfinite(initial_cash) or initial_cash <= 0:
            raise ValueError("initial_cash must be finite and positive")
        for name, value in (("fee_rate", fee_rate), ("slippage_rate", slippage_rate)):
            if not np.isfinite(value) or not 0 <= value < 1:
                raise ValueError(f"{name} must be finite and in [0, 1)")
        self.initial_cash = float(initial_cash)
        self.fee_rate = float(fee_rate)
        self.slippage_rate = float(slippage_rate)
        self.error_memory = error_memory
        self.diagnostic = diagnostic
        self.execution = execution or ExecutionConfig.legacy(fee_rate, slippage_rate)

    def run(self, data: pd.DataFrame, strategy: Strategy) -> BacktestResult:
        """Run a strategy and safely record failures when error memory is enabled."""
        try:
            return self._run(data, strategy)
        except Exception as exc:
            if self.error_memory is not None:
                try:
                    self.error_memory.record(exc, context="BacktestEngine.run")
                except Exception:
                    # Diagnostics must not mask the original exception.
                    pass
            raise

    def _run(self, data: pd.DataFrame, strategy: Strategy) -> BacktestResult:
        """Run a strategy over validated candles and return accounting records."""
        frame = validate_ohlcv(data)
        from autobacktest.journal import check_sample, analyze
        if not self.diagnostic:
            check_sample(frame.timestamp)
        lengths = sorted({n for q in (1, 2, 3) if (n := len(frame) * q // 4) > 0})
        prefix_decisions = []
        if hasattr(strategy, "generate_signals"):
            signals = strategy.generate_signals(frame)
            if not isinstance(signals, pd.Series):
                raise TypeError("strategy must return a pandas Series")
            if not signals.index.equals(frame.index):
                raise ValueError("strategy signals must preserve the input index")
            try:
                values = pd.to_numeric(signals, errors="raise").to_numpy(dtype=float)
            except (TypeError, ValueError) as exc:
                raise ValueError("strategy signals must be numeric target positions") from exc
            if not np.isfinite(values).all() or not np.isin(values, [0.0, 1.0]).all():
                raise ValueError("strategy signals must contain only finite 0/1 target positions")
            _check_signal_prefixes(frame, strategy, signals, lengths)
        else:
            # Fill-dependent strategies expose a per-bar decision callback.
            for n in lengths:
                prefix_decisions.append((n, deepcopy(strategy).prepare_decisions(frame.iloc[:n])))
        decision = strategy.prepare_decisions(frame) if hasattr(strategy, "prepare_decisions") else None

        cash = self.initial_cash
        quantity = 0.0
        equity_rows: list[dict[str, Any]] = []
        trade_rows: list[dict[str, Any]] = []

        costs = self.execution
        history = costs.history(frame)
        target = 0
        average_entry = 0.
        for i, candle in frame.iterrows():
            ref = candle["open"]
            capacity = costs.capacity(candle["volume"])
            if target and cash > 0 and capacity:
                qty = costs.buy_quantity(cash, ref, capacity, history[i])
                side = 1
            else:
                qty = min(quantity, capacity) if not target else 0.
                side = -1
            if qty:
                fill = costs.fill(candle.timestamp, ref, side, qty, "taker", history[i])
                if fill and side == 1 and quantity == 0 and hasattr(strategy, "accepts_entry"):
                    if not strategy.accepts_entry(frame.timestamp.iloc[i-1], fill["price"]):
                        fill = None
                if fill:
                    if side == 1:
                        average_entry = (average_entry*quantity + fill["notional"])/(quantity+qty)
                    cash -= side*fill["notional"] + fill["fee"]
                    if abs(cash) <= 4*np.spacing(fill["notional"]+fill["fee"]):
                        cash = 0.
                    quantity += side*qty
                    trade_rows.append(fill)
            target = decision(i, quantity, average_entry) if decision else int(values[i])
            for n, prefix_decision in prefix_decisions:
                if i < n and prefix_decision(i, quantity, average_entry) != target:
                    raise _lookahead_error(frame, i)
            close_price = float(candle["close"])
            equity_rows.append(
                {
                    "timestamp": candle["timestamp"],
                    "close": close_price,
                    "cash": cash,
                    "quantity": quantity,
                    "position": int(quantity > 0.0),
                    "equity": cash + quantity * close_price,
                }
            )

        equity_curve = pd.DataFrame(equity_rows)
        trades = pd.DataFrame(
            trade_rows,
            columns=FILL_COLUMNS,
        )
        final_equity = float(equity_curve["equity"].iloc[-1])
        result = BacktestResult(
            equity_curve=equity_curve,
            trades=trades,
            initial_cash=self.initial_cash,
            final_cash=float(cash),
            final_equity=final_equity,
            total_return_pct=(final_equity / self.initial_cash - 1.0) * 100.0,
        )
        if self.diagnostic:
            return result
        from dataclasses import replace
        return replace(result, journal=dict(analyze(frame, result, strategy), execution=costs.provenance()))
