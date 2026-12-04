"""Run and review chronological strategy backtests."""

import argparse
import csv
import io
import json
import re
import shutil
from collections.abc import Mapping
from dataclasses import asdict
from math import ceil, isfinite
from pathlib import Path
from uuid import uuid4

import pandas as pd
import yaml

from . import claim_check, validator
from . import pipeline
from .costs import _nonnegative, _read_config
from .data import _DECLARED_UTC, _NAIVE_TIMESTAMPS, _TIMESTAMP_UNITS, _parse_timestamps, DataError, load_ohlcv
from .engine import _NO_FUNDING, run_backtest
from .metrics import _BOOTSTRAP_RESAMPLES, _BOOTSTRAP_SEED, _MIN_TRADES, compute_metrics
from .report_html import _load_trades, write_dashboard
from .robustness import run_robustness
from .spec import StrategySpec, UnsupportedError
from .splits import get_split
from .stats.bootstrap import trade_r_intervals


_RUNS = Path("runs")
_SPLITS = ("train", "validation", "test")
_CRITIC_SPLITS = _SPLITS[:2]
_DIGIT_WORDS = "zero one two three four five six seven eight nine".split()
_ZERO_COSTS = "COSTS ARE ZERO: net equals gross"
_FUNDING_WITH_ZERO_COSTS = "Funding is reported separately and can change net P&L."
_KEEP_STRATEGY = "Keep the original strategy. No tested change passed all gates."
_DEFAULT_MAX = 6


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _capital(value):
    try:
        capital = float(value)
    except ValueError:
        capital = 0.0
    if not isfinite(capital) or capital <= 0:
        raise argparse.ArgumentTypeError("starting capital must be finite and positive")
    return capital


def _periods_per_year(value):
    try:
        periods = int(value)
    except ValueError:
        periods = 0
    if periods <= 0:
        raise argparse.ArgumentTypeError("periods per year must be a positive integer")
    return periods


def _load_funding(path, timestamp_unit, tz):
    data = pd.read_csv(path)
    if set(data.columns) != {"timestamp", "rate"}:
        raise DataError("Funding CSV must contain timestamp and rate columns")
    index = _parse_timestamps(data["timestamp"], timestamp_unit)
    rates = pd.to_numeric(data["rate"]).tolist()
    if index.hasnans or index.has_duplicates or not all(map(isfinite, rates)):
        raise DataError("Funding requires unique timestamps and finite rates")
    assumption = None
    if index.tz is None and len(index):
        assumption = _DECLARED_UTC if tz == "UTC" else _NAIVE_TIMESTAMPS
        index = index.tz_localize("UTC")
    return [(stamp.isoformat(), rate) for stamp, rate in sorted(zip(index, rates))], assumption


def _run(args):
    spec_json = _read_json(args.spec)
    spec = StrategySpec.from_dict(spec_json)
    if args.funding is not None and spec.market != "perp":
        raise ValueError("--funding requires market perp")
    costs = _read_config(args.costs) if args.costs is not None else _read_config()
    rates = [_nonnegative(value, key) for key, value in costs.items()
             if key.endswith("_rate") or key == "slippage_value"]
    zero_costs = not any(rates)
    if zero_costs and not args.allow_zero_costs:
        raise ValueError(f"{_ZERO_COSTS}. Pass --allow-zero-costs to proceed.")
    bars, quality = load_ohlcv(args.data, timestamp_unit=args.timestamp_unit, tz=args.tz)
    config = {**costs, "initial_capital": args.capital, "periods_per_year": args.periods_per_year}
    defaults = {
        **costs,
        "splits.ratios": {"train": 0.6, "validation": 0.2, "test": 0.2},
        "metrics.bootstrap_resamples": _BOOTSTRAP_RESAMPLES,
        "metrics.bootstrap_confidence_pct": 95,
        "metrics.minimum_trades": _MIN_TRADES,
        "robustness.monte_carlo_trials": 1000,
        "robustness.monte_carlo_percentiles": [5, 50, 95],
        "robustness.slippage_multiplier": 2,
        "robustness.sensitivity_parameter_limit": 4,
        "robustness.sensitivity_changes_pct": [-20, 0, 20],
        "robustness.sensitivity_pnl_drop_fraction": 0.5,
        "validator.bootstrap_seed": _BOOTSTRAP_SEED,
        "validator.bootstrap_resamples": _BOOTSTRAP_RESAMPLES,
        "validator.max_dd_worsen_pct": validator._MAX_DD_WORSEN_PCT,
        "validator.test_alpha": validator._TEST_ALPHA,
        "validator.minimum_test_trades": validator._MIN_TEST_TRADES,
    }
    if zero_costs:
        defaults["costs.warning"] = _ZERO_COSTS
    if args.funding is not None:
        config["funding_rates"], timestamp_assumption = _load_funding(args.funding, args.timestamp_unit, args.tz)
        if timestamp_assumption is not None:
            defaults["funding.timestamps"] = timestamp_assumption
        if zero_costs:
            defaults["funding.zero_costs_note"] = _FUNDING_WITH_ZERO_COSTS

    run_id = uuid4().hex
    _RUNS.mkdir(exist_ok=True)
    run_dir = _RUNS / f"tmp-{run_id}"
    run_dir.mkdir()
    try:
        bars.attrs["run_id"] = run_dir.name
        all_trades, metrics, robustness, intervals = [], {}, {}, {}
        if spec.market == "perp":
            metrics["funding_modelled"] = args.funding is not None
        robustness_path = run_dir / "robustness.json"
        for split in _SPLITS:
            partition = get_split(bars, split)
            trades, equity = run_backtest(spec, partition, config, initial_capital=args.capital)
            metrics[split] = compute_metrics(trades, equity)
            intervals[split] = trade_r_intervals(trades)
            defaults.update(equity.attrs["assumptions_ledger"].entries)
            all_trades.append(trades.assign(split=split))
            checks = run_robustness(
                spec, partition, config, initial_capital=args.capital, path=robustness_path
            )
            defaults.update(checks.pop("assumptions"))
            robustness[split] = checks

        stated = {"initial_capital": args.capital, "metrics.periods_per_year": args.periods_per_year}
        if args.costs is not None:
            stated["costs.profile"] = args.costs
        if args.timestamp_unit is not None:
            stated["timestamps.unit"] = args.timestamp_unit
        for field in ("timestamps", "funding.timestamps"):
            if defaults.get(field) == _DECLARED_UTC:
                stated[field] = defaults.pop(field)
        assumptions = [{"field": field, "value": value, "source": "user_stated"}
                       for field, value in stated.items()]
        assumptions.extend(
            {"field": field, "value": value, "source": "default_assumed"}
            for field, value in sorted(defaults.items())
        )
        quality_json = asdict(quality)
        spacing = quality_json.pop("median_bar_spacing")
        quality_json["median_bar_spacing_seconds"] = spacing.total_seconds() if spacing is not None else None

        pd.concat(all_trades, ignore_index=True).to_csv(run_dir / "trades.csv", index=False)
        _write_json(run_dir / "metrics.json", metrics)
        _write_json(run_dir / "mean_r.json", intervals)
        _write_json(robustness_path, robustness)
        _write_json(run_dir / "assumptions.json", assumptions)
        _write_json(run_dir / "data_quality.json", quality_json)
        _write_json(run_dir / "spec.json", spec_json)
        _write_json(run_dir / "run_config.json", config)
        bars.to_csv(run_dir / "bars.csv")
        _report(run_dir)
        run_dir.rename(_RUNS / run_id)
    finally:
        if run_dir.exists():
            shutil.rmtree(run_dir)
    print(run_id)


def _critic_pack(run_dir):
    parts = []
    for artifact in ("metrics", "robustness", "mean_r"):
        if artifact == "mean_r" and not (run_dir / "mean_r.json").exists():
            continue
        data = _read_json(run_dir / f"{artifact}.json")
        visible = {split: data[split] for split in _CRITIC_SPLITS}
        parts.append(f"## {artifact.title()}\n\n```json\n{json.dumps(visible, indent=2)}\n```")

    with (run_dir / "trades.csv").open(encoding="utf-8", newline="") as source:
        rows = csv.DictReader(source)
        visible = io.StringIO(newline="")
        writer = csv.DictWriter(visible, fieldnames=rows.fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(row for row in rows if row["split"] in _CRITIC_SPLITS)
    parts.append(f"## Trades\n\n```csv\n{visible.getvalue()}```")
    parts.append(Path(__file__).with_name("prompts").joinpath("critic.md").read_text(encoding="utf-8"))
    (run_dir / "critic_input.md").write_text("\n\n".join(parts), encoding="utf-8")


def _validation_inputs(run_dir):
    config = _read_json(run_dir / "run_config.json")
    bars = pd.read_csv(run_dir / "bars.csv", index_col="timestamp", float_precision="round_trip")
    bars.index = pd.to_datetime(bars.index)
    return bars, config


def _validate(run_dir, hypothesis_path):
    bars, config = _validation_inputs(run_dir)
    validator.validate(_read_json(run_dir / "spec.json"), _read_json(hypothesis_path), bars, config, run_dir.name)


def _explore(spec, closed, *, explore=True, bar_index=None):
    def path_exists(path):
        try:
            validator._diff_location(spec, path.split("."), path)
        except ValueError:
            return False
        return True

    def hypothesis(rule, measure, observed, path, value, mechanism, metric, direction, falsifier):
        return {
            "id": rule, "observed": {measure: float(observed)}, "mechanism": mechanism,
            "diff": {path: value}, "predicted": {"metric": metric, "direction": direction},
            "falsifier": falsifier,
        }

    exits = spec.get("exit", {})
    costs = closed["costs"].sum(skipna=False)
    gross = closed["gross_pnl"].sum(skipna=False)
    reasons = closed["exit_reason"]
    tp_share = reasons.eq("tp").mean()
    trail_mean = closed.loc[reasons.eq("trail"), "net_pnl"].mean()
    if costs > abs(gross) and path_exists("exit.sl.value"):
        yield hypothesis(
            "R1", "total_costs", costs, "exit.sl.value", exits["sl"]["value"] * 1.5,
            "Fixed round-trip costs are large relative to the risk unit; a wider stop lowers cost per unit of R.",
            "expectancy", "up", "Candidate expectancy does not exceed baseline on validation and test.",
        )
    if tp_share < 0.25 and path_exists("exit.tp.value") and exits["tp"].get("unit") == "r_multiple":
        yield hypothesis(
            "R2", "tp_exit_share", tp_share, "exit.tp.value", 1.5,
            "The target is reached rarely; a nearer target may realise more winners.",
            "win_rate", "up", "Win rate does not rise or expectancy does not improve out of sample.",
        )
    if exits.get("trailing") is not None and trail_mean < closed["net_pnl"].mean() and path_exists("exit.trailing"):
        yield hypothesis(
            "R3", "trail_mean_net_pnl", trail_mean, "exit.trailing", None,
            "Trailing exits realise less than average and raise trade count and costs.",
            "total_costs", "down", "Costs do not fall or expectancy does not improve out of sample.",
        )
    if not explore:
        return

    if path_exists("exit.time_stop") and exits["time_stop"] is None and bar_index is not None:
        winners = closed.loc[closed["net_pnl"].gt(0)]
        if not winners.empty:
            starts = bar_index.get_indexer(winners["entered"])
            ends = bar_index.get_indexer(winners["exited"])
            holds = pd.Series((ends - starts)[(starts >= 0) & (ends >= starts)], dtype=float)
            if not holds.empty:
                median = holds.median()
                yield hypothesis(
                    "R5", "median_hold_bars_winners", median, "exit.time_stop", max(2, ceil(3 * median)),
                    "Winners are resolved quickly; capping the holding time may cut slow losers.",
                    "expectancy", "up", "Expectancy does not improve out of sample.",
                )

    for index, condition in enumerate(spec.get("entry", {}).get("conditions", [])):
        for side in ("left", "right"):
            operand = condition[side]
            if not isinstance(operand, Mapping) or "n" not in operand:
                continue
            path = f"entry.conditions[{index}].{side}.n"
            length = operand["n"]
            neighbours = dict.fromkeys(max(2, round(length * factor)) for factor in (0.8, 1.2))
            for value in neighbours:
                if value == length:
                    continue
                yield {
                    "id": "R4", "observed": {"parameter": path, "value": length}, "diff": {path: value},
                    "mechanism": "Parameter sensitivity check: does the result depend on the exact indicator setting?",
                    "predicted": {"metric": "expectancy", "direction": "up"},
                    "falsifier": "Candidate expectancy does not exceed baseline out of sample.",
                }


def _candidate_fits_bars(candidate, bar_index):
    if candidate["id"] == "R5":
        try:
            validator._walk_forward_edges(len(bar_index), candidate["diff"]["exit.time_stop"])
        except ValueError:
            return False
    return True


_IMPROVEMENT_METRICS = {"n_trades": "closed_trades", "net_pnl": "net_pnl", "expectancy": "expectancy",
                        "win_rate": "win_rate", "profit_factor": "profit_factor",
                        "max_drawdown_depth": "max_drawdown"}


def _improvement_splits(result):
    splits = {}
    for split in _SPLITS:
        comparison = result["splits"].get(split)
        if isinstance(comparison, list):
            comparison = comparison[-1]
        splits[split] = None if comparison is None else {
            side: {field: comparison[side][source] for field, source in _IMPROVEMENT_METRICS.items()
                   if source in comparison[side]}
            for side in ("baseline", "candidate")
        }
    return splits


def _spec_value(value):
    if value is None:
        return "off"
    if isinstance(value, Mapping):
        return ", ".join(f"{key}: {_spec_value(item)}" for key, item in value.items())
    if isinstance(value, list):
        return ", ".join(map(_spec_value, value))
    return format(value, ".12g") if isinstance(value, float) else str(value)


def _operand_text(operand):
    if not isinstance(operand, Mapping):
        return _spec_value(operand)
    if "col" in operand and "ind" not in operand:
        return operand["col"]
    name = operand["ind"].upper()
    if "n" not in operand:
        return name
    col = f" on {operand['col']}" if "col" in operand else ""
    return f"{name}({operand['n']}){col}"


def _exit_text(distance):
    if not isinstance(distance, Mapping):
        return _spec_value(distance)
    unit = distance["unit"]
    if "activate_at_r" in distance:
        return f"activates at {_spec_value(distance['activate_at_r'])} R and trails by {_spec_value(distance['distance_r'])} R"
    value = distance["value"]
    if unit == "pct":
        return f"{value:.1%} of entry price"
    if unit == "indicator_pct":
        return f"{value:.1%} beyond {_operand_text(distance['ind'])}"
    if unit == "atr":
        return f"{_spec_value(value)} × ATR({distance['atr_n']})"
    return f"{_spec_value(value)} {'R' if unit == 'r_multiple' else 'price units'}"


def _unchanged_text(spec, diff, cost_profile):
    operators = {"cross_above": "crosses above", "cross_below": "crosses below", ">": "is above",
                 "<": "is below", ">=": "is at or above", "<=": "is at or below"}
    entry = spec["entry"]
    conditions = [f"{_operand_text(rule['left'])} {operators[rule['op']]} {_operand_text(rule['right'])}"
                  for rule in entry["conditions"]]
    joiner = " and " if entry["mode"] == "all" else " or "
    date_range = spec["data_range"]
    parts = [("timeframe", f"Timeframe: {spec['timeframe']}"),
             ("data_range", f"Data range: {date_range['start']} to {date_range['end']}"),
             ("entry", f"Entry: {entry.get('side', 'long')} when {joiner.join(conditions)}")]
    for name, label in (("sl", "Stop-loss"), ("tp", "Take-profit target"),
                        ("trailing", "Trailing stop"), ("time_stop", "Time stop (bars)")):
        parts.append((f"exit.{name}", f"{label}: {_exit_text(spec['exit'][name])}"))
    sizing, quantity = next(iter(spec["sizing"].items()))
    size = f"{quantity:.1%} of capital" if sizing == "risk_pct" else f"{_spec_value(quantity)} units"
    parts.extend((("sizing", f"Position size: {size}"), ("costs", f"Cost profile: {cost_profile}")))
    changed = [validator._diff_parts(path) for path in diff]
    untouched = []
    for path, description in parts:
        fields = validator._diff_parts(path)
        if not any(fields[:len(change)] == change or change[:len(fields)] == fields for change in changed):
            untouched.append(description)
    return "UNCHANGED: " + ". ".join(untouched) + "."


def _describe_improvement(spec, item, labels, cost_profile, result):
    changes = []
    for path, new in item["diff"].items():
        parts = validator._diff_parts(path)
        container, key = validator._diff_location(spec, parts, path)
        label = labels.get(path, path)
        if (len(parts) == 5 and parts[:2] == ["entry", "conditions"]
                and parts[3] in ("left", "right") and parts[4] == "n"):
            label = f"{container['ind'].upper()} length"
        changes.append(f"CHANGED: {label} from {_spec_value(container[key])} to {_spec_value(new)}.")
    item["change_text"] = " ".join(changes)
    item["unchanged_text"] = _unchanged_text(spec, item["diff"], cost_profile)
    observations = {
        "total_costs": "Closed trades incurred {value:,.2f} USDT in total costs.",
        "tp_exit_share": "The take-profit target closed {value:.1%} of trades.",
        "trail_mean_net_pnl": "Trades closed by a trailing stop averaged {value:,.2f} USDT in net P&L.",
        "median_hold_bars_winners": "Winning closed trades had a median holding time of {value:g} bars.",
    }
    observed = item["observed"]
    if "parameter" in observed:
        item["why_text"] = "Parameter sensitivity check: does the result depend on the exact setting?"
    else:
        item["why_text"] = next((template.format(value=observed[key]) for key, template in observations.items()
                                 if key in observed), "This hypothesis was supplied for validation.")

    deltas = {}
    for split, comparison in item["splits"].items():
        if comparison is None:
            continue
        deltas[split] = {}
        for metric in _IMPROVEMENT_METRICS:
            old, new = (comparison[side].get(metric) for side in ("baseline", "candidate"))
            deltas[split][metric] = None if old is None or new is None else new - old
    item["deltas"] = deltas
    pooled = result.get("pooled_oos", {})
    interval = pooled.get("diff_ci_95", {})
    item["paired_diff"] = {"mean": pooled.get("diff_mean_net_r"), "ci_low": interval.get("lower"),
                           "ci_high": interval.get("upper"), "n": pooled.get("trades")}
    item["gates"] = result.get("gates", [])
    if item["verdict"] == "ACCEPT":
        item["verdict_text"] = "ACCEPTED: all gates passed."
    else:
        verdict = "REJECTED" if item["verdict"] == "REJECT" else "INCONCLUSIVE"
        failed = [f"{gate['name']} ({gate['detail']})" for gate in item["gates"] if not gate["passed"]]
        item["verdict_text"] = verdict + (" because: " + ", ".join(failed) if failed else "")


def _write_improvement(run_dir, improvement, spec):
    improvement["summary_text"] = improvement["headline"]
    accepted = [item for item in improvement["hypotheses"] if item["verdict"] == "ACCEPT"]
    strategy = run_dir / "spec_improved.json"
    ledger_path = run_dir / "assumptions.json"
    ledger = _read_json(ledger_path)
    updated_ledger = [row for row in ledger if row["field"] != "improvement.applied"]
    if accepted:
        changes = " ".join(item["change_text"] for item in accepted)
        combined = {path: value for item in accepted for path, value in item["diff"].items()}
        improved = asdict(validator._apply_diff(spec, combined, assumed=True))
        if improved["execution"] is None:
            del improved["execution"]
        _write_json(strategy, improved)
        updated_ledger.append({"field": "improvement.applied", "value": changes, "source": "default_assumed"})
        improvement["strategy_after_text"] = "Strategy after improvements: original strategy plus " + changes
    else:
        strategy.unlink(missing_ok=True)
        improvement["strategy_after_text"] = _KEEP_STRATEGY
    if updated_ledger != ledger:
        _write_json(ledger_path, updated_ledger)
    _write_json(run_dir / "improvement.json", improvement)
    lines = [improvement["headline"]]
    _table(lines, ("Baseline run", "Mode"), [(improvement["baseline_run"], improvement["mode"])])
    for item in improvement["hypotheses"]:
        _table(lines, ("Field", "Value"), ((field, value) for field, value in item.items() if field != "splits"))
        rows = []
        for split, comparison in item["splits"].items():
            if comparison is None:
                rows.append((split, None, None, None))
                continue
            rows.extend((split, metric, value, comparison["candidate"][metric])
                        for metric, value in comparison["baseline"].items())
        _table(lines, ("Split", "Metric", "Baseline", "Candidate"), rows)
    (run_dir / "improvement.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_dashboard(run_dir)


def _improve(run_dir, *, explore=False, source=None, maximum=_DEFAULT_MAX):
    hypotheses = []
    improvement = {"baseline_run": run_dir.name, "mode": "default", "hypotheses": hypotheses}
    spec = _read_json(run_dir / "spec.json")
    if source is None:
        closed, _ = _load_trades(run_dir, _CRITIC_SPLITS)
        if not explore:
            pnl = closed["net_pnl"].to_numpy(dtype=float)
            interval = validator._bootstrap_ci(pnl)
            lower = interval["lower"]
            if lower is None or pnl.mean() <= 0 or lower <= 0:
                improvement["headline"] = "No demonstrable edge in train+validation: no tweaks proposed."
                _write_improvement(run_dir, improvement, spec)
                return
        else:
            improvement["mode"] = "explore"
        inputs = _validation_inputs(run_dir) if explore else None
        index = inputs[0].index if inputs else None
        candidates = [candidate for candidate in _explore(spec, closed, explore=explore, bar_index=index)
                      if _candidate_fits_bars(candidate, index)]
    else:
        inputs = None
        improvement["mode"] = "from"
        candidates = _read_json(source)["hypotheses"]
        if len(candidates) > maximum:
            raise ValueError("Too many hypotheses for --max")

    if candidates and maximum:
        bars, config = inputs or _validation_inputs(run_dir)
        labels = yaml.safe_load((Path(__file__).with_name("config") / "labels.yaml").read_text(encoding="utf-8"))
        ledger = _read_json(run_dir / "assumptions.json")
        cost_profile = next((row["value"] for row in ledger if row["field"] == "costs.profile"), "default")
        for candidate in candidates[:maximum]:
            item = {field: candidate[field] for field in ("id", "mechanism", "diff", "predicted", "falsifier")}
            item["observed"] = candidate["observed"] if source is None else {}
            diff = item["diff"]
            try:
                if isinstance(diff.get("diff"), Mapping):
                    # Keep a literal "diff" path from being unwrapped as a legacy hypothesis.
                    batch = validator.validate(spec, [diff], bars, config, run_dir.name)
                    result = batch["hypotheses"][0]
                else:
                    result = validator.validate(spec, diff, bars, config, run_dir.name)
            except ValueError as exc:
                if str(exc).startswith("Unknown diff path:"):
                    raise ValueError("Unknown diff path") from exc
                raise
            item.update(k=result["k"], verdict=result["verdict"], splits=_improvement_splits(result))
            _describe_improvement(spec, item, labels, cost_profile, result)
            hypotheses.append(item)

    accepted = [item["id"] for item in hypotheses if item["verdict"] == "ACCEPT"]
    if accepted:
        improvement["headline"] = "ACCEPTED: " + ", ".join(accepted)
    elif hypotheses and all(item["verdict"] == "REJECT" for item in hypotheses):
        improvement["headline"] = "No tested change improved out-of-sample results."
    else:
        improvement["headline"] = "INCONCLUSIVE: insufficient out-of-sample evidence."
    _write_improvement(run_dir, improvement, spec)


def _value(value):
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _label(field):
    # Spell out indices in display labels so claim_check sees only numeric findings.
    return re.sub(r"\[([0-9]+)\]", lambda match: "[" + "-".join(
        _DIGIT_WORDS[int(digit)] for digit in match[1]
    ) + "]", field)


def _table(lines, headers, rows):
    lines.extend(["", "| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"])
    for row in rows:
        cells = [_value(cell).replace("|", "\\|").replace("\n", "<br>") for cell in row]
        lines.append("| " + " | ".join(cells) + " |")


def _metric_rows(metrics):
    for key, metric in metrics.items():
        if key == "open_trades" or key.endswith("_ci_95"):
            continue
        interval = metrics.get(f"{key}_ci_95", {})
        value, status = metric, "PASS"
        if isinstance(metric, dict) and "status" in metric:
            value, status = metric["value"], metric["status"]
            interval = interval.get("value", interval)
        yield key, value, interval.get("lower"), interval.get("upper"), status


def _robustness_rows(checks):
    for metric, results in checks["monte_carlo"].items():
        for percentile, value in results.items():
            yield "monte_carlo", f"{metric} percentile {percentile[1:]}", value
    for metric, value in checks["cost_stress"].items():
        if metric != "mean_r":
            yield "cost_stress", metric, value
    for param, result in checks["sensitivity"].items():
        label = _label(param)
        yield "sensitivity", f"{label} flag", result["flag"]
        for level, values in result["levels"].items():
            yield "sensitivity", f"{label} {level.lstrip('+')}", values


def _report(run_dir):
    paths = {name: run_dir / f"{name}.json" for name in ("assumptions", "data_quality", "metrics", "robustness")}
    data = {name: _read_json(path) for name, path in paths.items()}
    comparison_paths = list(run_dir.glob("comparison-*.json"))
    latest = run_dir / "comparison.json"
    if latest.exists():
        comparison_paths.append(latest)
    comparisons = {item["k"]: item for item in map(_read_json, comparison_paths)}

    lines = []
    ledger_values = [item["value"] for item in data["assumptions"]]
    lines.extend(warning for warning in (_ZERO_COSTS, _NO_FUNDING, _FUNDING_WITH_ZERO_COSTS)
                 if warning in ledger_values)
    if lines:
        lines.append("")
    if comparisons and all(item["verdict"] == "REJECT" for item in comparisons.values()):
        lines.extend(["No tested change improved out-of-sample results.", ""])
    lines.append("# Assumptions Ledger")
    _table(lines, ("Field", "Value", "Source"), (
        (_label(item["field"]), item["value"], item["source"]) for item in data["assumptions"]
    ))
    lines.extend(["", "## Data Quality"])
    _table(lines, ("Field", "Value"), data["data_quality"].items())

    lines.extend(["", "## Metrics"])
    for split in _SPLITS:
        lines.extend(["", f"### {split.upper()}"])
        _table(lines, ("Metric", "Value", "CI lower", "CI upper", "sample_gate"),
               _metric_rows(data["metrics"][split]))

    lines.extend(["", "## Robustness"])
    for split in _SPLITS:
        lines.extend(["", f"### {split.upper()}"])
        _table(lines, ("Check", "Measure", "Result"), _robustness_rows(data["robustness"][split]))

    for k, comparison in sorted(comparisons.items()):
        lines.extend(["", f"## Hypothesis {k}", "", f"Verdict **{comparison['verdict']}**"])
        for split in _SPLITS:
            lines.extend(["", f"### {split.upper()}"])
            result = comparison["splits"][split]
            _table(lines, ("Metric", "Baseline", "Candidate"), (
                (metric, value, result["candidate"][metric]) for metric, value in result["baseline"].items()
            ))

    report_path = run_dir / "report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    evidence_paths = [*paths.values(), *comparison_paths]
    if any(row["field"] == "improvement.applied" for row in data["assumptions"]):
        evidence_paths.extend(run_dir / name for name in ("spec.json", "improvement.json"))
    evidence = claim_check.check(report_path.read_text(encoding="utf-8"), evidence_paths)
    if evidence["status"] != "ok":
        raise ValueError("claim_check failed: " + ", ".join(evidence["reasons"]))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m autobacktest")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("spec", type=Path)
    run.add_argument("data", type=Path)
    run.add_argument("--capital", required=True, type=_capital)
    run.add_argument("--periods-per-year", required=True, type=_periods_per_year)
    run.add_argument("--costs")
    run.add_argument("--allow-zero-costs", action="store_true")
    run.add_argument("--funding", type=Path)
    run.add_argument("--timestamp-unit", choices=_TIMESTAMP_UNITS)
    run.add_argument("--tz", choices=("UTC",))
    pipeline_commands = ("pipeline", "backtest", "evidence", "critique", "replay")
    for name in pipeline_commands:
        stage = commands.add_parser(name)
        stage.add_argument("--out", type=Path, default=pipeline.DEFAULT_OUT)
        if name != "critique":
            stage.add_argument("--card", type=Path, required=True)
            stage.add_argument("--data", type=Path, required=True)
            stage.add_argument("--capital", type=_capital, default=10_000)
            stage.add_argument("--periods-per-year", type=_periods_per_year, default=8760)
            stage.add_argument("--costs", default="crypto")
            stage.add_argument("--timestamp-unit", choices=_TIMESTAMP_UNITS)
        if name in ("pipeline", "critique", "replay"):
            stage.add_argument("--auto", action="store_true")
    for name in ("critic-pack", "validate", "report", "improve"):
        command = commands.add_parser(name)
        command.add_argument("id")
        if name == "validate":
            command.add_argument("hypothesis", type=Path)
        if name == "improve":
            mode = command.add_mutually_exclusive_group()
            mode.add_argument("--explore", action="store_true")
            mode.add_argument("--from", dest="source", type=Path)
            command.add_argument("--max", dest="maximum", type=int, default=_DEFAULT_MAX)

    args = parser.parse_args(argv)
    try:
        if args.command in pipeline_commands:
            pipeline.execute(args)
        elif args.command == "run":
            _run(args)
        else:
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.id):
                raise ValueError("id must be a run directory name")
            run_dir = _RUNS / args.id
            if not run_dir.is_dir():
                raise ValueError(f"Unknown run id: {args.id}")
            if args.command == "validate":
                _validate(run_dir, args.hypothesis)
            elif args.command == "critic-pack":
                _critic_pack(run_dir)
            elif args.command == "improve":
                if args.maximum < 0:
                    raise ValueError("--max must be nonnegative")
                _improve(run_dir, explore=args.explore, source=args.source, maximum=args.maximum)
            else:
                _report(run_dir)
                write_dashboard(run_dir)
    except (OSError, ValueError, KeyError, TypeError, DataError, UnsupportedError) as exc:
        parser.exit(1, f"error: {exc}\n")
    return 0
