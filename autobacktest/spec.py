from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from datetime import date, time
from math import isfinite


class UnsupportedError(ValueError):
    pass


@dataclass
class AssumptionsLedger:
    entries: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class Condition:
    left: Mapping | int | float
    op: str
    right: Mapping | int | float


@dataclass(frozen=True)
class StrategySpec:
    instrument: str
    timeframe: str
    data_range: Mapping
    entry: Mapping
    exit: Mapping
    sizing: Mapping
    session_filter: Mapping | None
    max_positions: int
    sources: Mapping[str, str]
    market: str
    execution: Mapping | None = None

    @classmethod
    def from_dict(cls, values: Mapping) -> "StrategySpec":
        _check_fields(values, {item.name for item in fields(cls)} - {"execution"}, "spec",
                      optional=("execution",))
        if "execution" in values and values["execution"] is None:
            raise ValueError("execution must be a mapping")
        spec = cls(**values)
        spec.validate()
        return spec

    def validate(self) -> AssumptionsLedger:
        if self.market not in ("spot", "perp"):
            raise UnsupportedError("market must be spot or perp")
        if self.execution is not None:
            _check_fields(self.execution, {"entry", "exit"}, "execution")
            if any(value not in ("maker", "taker") for value in self.execution.values()):
                raise UnsupportedError("execution entry and exit must be maker or taker")
        for name in ("instrument", "timeframe"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        _check_fields(self.data_range, {"start", "end"}, "data_range")
        if date.fromisoformat(self.data_range["start"]) > date.fromisoformat(self.data_range["end"]):
            raise ValueError("data_range.start must be on or before data_range.end")

        conditions = _entry_conditions(self.entry)
        for condition in conditions:
            if condition["op"] not in (">", "<", ">=", "<=", "cross_above", "cross_below"):
                raise UnsupportedError(f"Unsupported operator {condition['op']!r}")
            _validate_operand(condition["left"])
            _validate_operand(condition["right"])

        _check_fields(self.exit, {"sl", "tp", "trailing", "time_stop"}, "exit")
        for name in ("sl", "tp", "trailing"):
            _validate_exit_distance(self.exit[name], f"exit.{name}")
        stop, target, trailing = (self.exit[name] for name in ("sl", "tp", "trailing"))
        if isinstance(target, Mapping) and target["unit"] == "r_multiple" and stop is None:
            raise UnsupportedError("r_multiple requires sl")
        r_trailing = isinstance(trailing, Mapping) and trailing["unit"] == "r_multiple"
        if r_trailing and (not isinstance(stop, Mapping) or stop["unit"] != "indicator_pct"):
            raise UnsupportedError("r_multiple trailing requires indicator_pct sl")
        if self.exit["time_stop"] is not None:
            if isinstance(self.exit["time_stop"], (Mapping, list, str)):
                raise UnsupportedError("Unsupported exit.time_stop construct")
            _positive_integer(self.exit["time_stop"], "exit.time_stop")

        if not isinstance(self.sizing, Mapping):
            raise ValueError("sizing must be a mapping")
        if set(self.sizing) not in ({"fixed_qty"}, {"risk_pct"}):
            raise UnsupportedError("sizing requires exactly one of fixed_qty or risk_pct")
        name, value = next(iter(self.sizing.items()))
        _positive_number(value, f"sizing.{name}")

        if self.session_filter is not None:
            _check_fields(self.session_filter, {"start", "end"}, "session_filter")
            for value in self.session_filter.values():
                time.fromisoformat(value)
        _positive_integer(self.max_positions, "max_positions")

        values = {item.name: getattr(self, item.name) for item in fields(self) if item.name != "sources"}
        if not isinstance(self.sources, Mapping):
            raise ValueError("sources must be a mapping")
        resolved_sources = {}
        ledger = AssumptionsLedger()
        for name, value in values.items():
            if name == "execution" and value is None:
                continue
            for path, parent, field_value in _field_paths(name, value):
                source = self.sources.get(path, resolved_sources.get(parent))
                if source is None and name in ("market", "execution"):
                    source = "user_stated"
                if source not in ("user_stated", "default_assumed"):
                    raise ValueError(f"A valid source is required for {path}")
                resolved_sources[path] = source
                if source == "default_assumed":
                    ledger.entries[path] = field_value
        unknown = self.sources.keys() - resolved_sources.keys()
        if unknown:
            raise UnsupportedError(f"Unknown source fields: {unknown!r}")
        if "side" not in self.entry:
            ledger.entries["entry.side"] = "long"
        if self.execution is None:
            ledger.entries.update({"execution.entry": "taker", "execution.exit": "taker"})
        operands = [condition[side] for condition in conditions for side in ("left", "right")]
        if isinstance(stop, Mapping) and stop["unit"] == "indicator_pct":
            operands.append(stop["ind"])
        if any(isinstance(value, Mapping) and value.get("ind") == "vwap" for value in operands):
            ledger.entries.update({"vwap.anchor": "utc_day", "vwap.price": "typical"})
        if r_trailing:
            ledger.entries.update({"trail.reference": "completed_bar_extremes", "trail.update": "next_bar"})
        return ledger


def _entry_conditions(entry):
    if isinstance(entry, str):
        raise UnsupportedError(f"Unsupported entry rule {entry!r}")
    _check_fields(entry, {"conditions", "mode"}, "entry", optional=("side",))
    side = entry.get("side", "long")
    if not isinstance(side, str) or side not in ("long", "short"):
        raise UnsupportedError(f"Unsupported entry.side {side!r}")
    if entry["mode"] not in ("all", "any"):
        raise UnsupportedError("entry.mode must be all or any")
    conditions = entry["conditions"]
    if isinstance(conditions, str):
        raise UnsupportedError(f"Unsupported entry rule {conditions!r}")
    if not isinstance(conditions, list) or not conditions:
        raise ValueError("entry.conditions must be a non-empty list")
    checked = []
    for condition in conditions:
        if isinstance(condition, str):
            raise UnsupportedError(f"Unsupported entry rule {condition!r}")
        if isinstance(condition, Condition):
            condition = vars(condition)
        _check_fields(condition, {"left", "op", "right"}, "condition")
        checked.append(condition)
    return checked


def _field_paths(path, value, parent=None):
    yield path, parent, value
    if isinstance(value, Condition):
        value = vars(value)
    if isinstance(value, Mapping):
        for key, child in value.items():
            yield from _field_paths(f"{path}.{key}", child, path)
    if isinstance(value, list):
        for index, child in enumerate(value):
            yield from _field_paths(f"{path}[{index}]", child, path)


def _check_fields(values, expected, name, *, optional=()):
    if not isinstance(values, Mapping):
        raise ValueError(f"{name} must be a mapping")
    unknown = values.keys() - expected.union(optional)
    if unknown:
        raise UnsupportedError(f"Unknown {name} fields: {unknown!r}")
    missing = expected - values.keys()
    if missing:
        raise ValueError(f"Missing {name} fields: {missing!r}")


def _validate_exit_distance(distance, name):
    if distance is None:
        return
    if isinstance(distance, Mapping):
        if "unit" not in distance:
            raise ValueError(f"Missing {name} fields: {{'unit'}}")
        unit = distance["unit"]
        if name == "exit.trailing" and unit == "r_multiple":
            _check_fields(distance, {"unit", "activate_at_r", "distance_r"}, name)
            for field_name in ("activate_at_r", "distance_r"):
                _positive_number(distance[field_name], f"{name}.{field_name}")
            return
        extra_unit = {"exit.sl": "indicator_pct", "exit.tp": "r_multiple"}.get(name)
        if not isinstance(unit, str) or unit not in ("price", "pct", "atr", extra_unit):
            raise UnsupportedError(f"Unsupported {name}.unit {unit!r}")
        if unit == "indicator_pct":
            _check_fields(distance, {"unit", "value", "ind"}, name)
            if not isinstance(distance["ind"], Mapping) or "ind" not in distance["ind"]:
                raise UnsupportedError("indicator_pct requires an indicator reference")
            _validate_operand(distance["ind"])
        elif unit == "r_multiple":
            _check_fields(distance, {"unit", "value"}, name)
        else:
            _check_fields(distance, {"unit", "value"}, name, optional=("atr_n",))
        value = distance["value"]
        if unit == "pct" and (not _is_number(value) or not 0 < value < 1):
            raise UnsupportedError("pct values are fractions of entry price (0.05 = 5%)")
        if unit == "indicator_pct" and (not _is_number(value) or not 0 < value < 1):
            raise UnsupportedError("indicator_pct values are fractions of the indicator price")
        _positive_number(value, f"{name}.value")
        if unit == "atr" or "atr_n" in distance:
            _positive_integer(distance.get("atr_n"), f"{name}.atr_n")
    elif isinstance(distance, (list, str)):
        raise UnsupportedError(f"Unsupported {name} construct")
    else:
        _positive_number(distance, name)


def _validate_operand(value):
    if _is_number(value):
        return
    if not isinstance(value, Mapping):
        raise UnsupportedError(f"Unsupported operand {value!r}")
    if "col" in value:
        _check_fields(value, {"col"}, "column reference")
        if value["col"] not in ("open", "high", "low", "close", "volume"):
            raise UnsupportedError(f"Unsupported column {value['col']!r}")
        return
    name = value.get("ind")
    if name not in ("sma", "ema", "rsi", "atr", "highest", "lowest", "prev", "vwap"):
        raise UnsupportedError(f"Unsupported indicator reference {value!r}")
    if name == "vwap":
        _check_fields(value, {"ind"}, "indicator reference")
        return
    expected = {"ind", "n"}
    if "col" in value and name != "atr":
        expected.add("col")
        _validate_operand({"col": value["col"]})
    _check_fields(value, expected, "indicator reference")
    _positive_integer(value["n"], f"{name}.n")


def _is_number(value):
    return type(value) is int or (type(value) is float and isfinite(value))


def _positive_number(value, name):
    if not _is_number(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")


def _positive_integer(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
