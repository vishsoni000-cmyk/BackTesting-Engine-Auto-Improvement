from collections.abc import Mapping
from math import isfinite
from numbers import Real
from pathlib import Path

import yaml


_CONFIG_PATH = Path(__file__).with_name("config") / "costs.yaml"


def _read_config(profile=None) -> dict:
    try:
        config = yaml.safe_load(_CONFIG_PATH.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError("Invalid costs configuration") from exc
    profiles = config.pop("profiles", {})
    if profile is not None:
        if profile not in profiles:
            raise ValueError(f"Unknown cost profile: {profile}")
        config.update(profiles[profile])
    return config


def _nonnegative(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a non-negative finite number")
    return value


def net_cost(trade: Mapping, config: Mapping | None = None) -> dict[str, float]:
    """Itemise both fills of a long or short trade, in price currency.

    Trade keys are side, qty, entry_price, exit_price and, for ticks, tick_size.
    """
    if config is None:
        config = _read_config()
    qty = _nonnegative(trade["qty"], "qty")
    entry_notional = qty * _nonnegative(trade["entry_price"], "entry_price")
    exit_notional = qty * _nonnegative(trade["exit_price"], "exit_price")
    side = trade["side"]
    if side == "long":
        buy_notional, sell_notional = entry_notional, exit_notional
    elif side == "short":
        buy_notional, sell_notional = exit_notional, entry_notional
    else:
        raise ValueError("side must be long or short")
    turnover = buy_notional + sell_notional
    execution = trade.get("execution") or {"entry": "taker", "exit": "taker"}
    fees = 0.0
    for fill, notional in (("entry", entry_notional), ("exit", exit_notional)):
        rate_key = f"fee_{execution[fill]}_rate"
        if execution[fill] not in ("maker", "taker"):
            raise ValueError("execution entry and exit must be maker or taker")
        if rate_key in config:
            fees += notional * _nonnegative(config[rate_key], rate_key)

    brokerage = turnover * _nonnegative(config["brokerage_rate"], "brokerage_rate")
    exchange = turnover * _nonnegative(config["exchange_charges_rate"], "exchange_charges_rate")
    tax_buy = _nonnegative(config["transaction_tax_buy_rate"], "transaction_tax_buy_rate")
    tax_sell = _nonnegative(config["transaction_tax_sell_rate"], "transaction_tax_sell_rate")
    stamp_buy = _nonnegative(config["stamp_duty_buy_rate"], "stamp_duty_buy_rate")
    stamp_sell = _nonnegative(config["stamp_duty_sell_rate"], "stamp_duty_sell_rate")
    gst_rate = _nonnegative(config["gst_rate"], "gst_rate")
    slippage_value = _nonnegative(config["slippage_value"], "slippage_value")
    if config["slippage_mode"] == "ticks":
        tick_size = _nonnegative(trade["tick_size"], "tick_size")
        slippage = (qty + qty) * tick_size * slippage_value
    elif config["slippage_mode"] == "pct":
        slippage = turnover * slippage_value
    else:
        raise ValueError("slippage_mode must be ticks or pct")

    costs = {
        "brokerage": brokerage,
        "exchange_charges": exchange,
        "transaction_tax": buy_notional * tax_buy + sell_notional * tax_sell,
        "gst": (brokerage + exchange) * gst_rate,
        "stamp_duty": buy_notional * stamp_buy + sell_notional * stamp_sell,
        "slippage": slippage,
        "fees": fees,
    }
    costs["total"] = sum(costs.values())
    return costs
