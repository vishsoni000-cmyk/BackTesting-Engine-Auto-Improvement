"""Offline critic handoff and validation-first, one-shot holdout replay."""

import json
import os
from hashlib import sha256
from html import escape
from pathlib import Path

import pandas as pd

import critic
from improve import write_atomic

from .costs import _read_config
from .data import load_ohlcv
from .engine import run_backtest
from .evidence import breakdowns, bucket_edges, entry_features, losing_tree_leaf, observations, split_summary
from .report_html import mean_r_card
from .robustness import stress_config
from .spec import StrategySpec
from .splits import _access_lock, get_split


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "runs" / "latest"
MIN_VALIDATION_FILLS = 30
SYNTHETIC_LABEL = "SYNTHETIC DATA - validation of the critic, not market evidence"
PROMPT = """Review this backtest using the supplied packet. Diagnose weaknesses using training
evidence. Propose causal entry filters only. Do not invent numbers. Cite numeric packet paths
and copy their values exactly. Use plain descriptions in summary fields and put numerical
claims in evidence. The test split is sealed. Return only a JSON object matching the schema.
Use empty arrays when evidence does not support an item. The hour set uses UTC fill times.
"""


def strict_object(**properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def array(items, **limits):
    return {"type": "array", "items": items, **limits}


def response_schema():
    mode = {"enum": ["allow", "skip"]}
    number = {"type": "number"}
    fields = {"summary": {"type": "string", "minLength": 1},
              "evidence": array(strict_object(path={"type": "string"}, value=number), minItems=1)}
    rule = {"oneOf": [
        strict_object(kind={"const": "feature"}, feature={"enum": ["volatility", "relative_volume"]},
                      op={"enum": list(critic.OPS)}, threshold=number),
        strict_object(kind={"const": "hour_set"}, mode=mode,
                      hours=array({"type": "integer", "minimum": 0, "maximum": 23},
                                  minItems=1, uniqueItems=True)),
        strict_object(kind={"const": "side"}, mode=mode, side={"enum": ["long", "short"]}),
        strict_object(kind={"const": "regime_flag"}, value={"type": "boolean"}),
    ]}
    return strict_object(weaknesses=array(strict_object(**fields)), proposals=array(strict_object(**fields, rule=rule)))


def save_json(path, value):
    write_atomic(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def load_json(path):
    return critic.read_json(path.read_text(encoding="utf-8-sig"))


def entry_mask(rule, features, side):
    if rule is None:
        return None
    kind = rule["kind"]
    if kind == "feature":
        values = features[rule["feature"]]
        return critic.OPS[rule["op"]](values, rule["threshold"]) & values.notna()
    if kind == "regime_flag":
        return features["regime_flag"].eq(rule["value"])
    if kind == "hour_set":
        keep = features["hour_of_day"].isin(rule["hours"])
    else:
        keep = pd.Series(side == rule["side"], index=features.index)
    return keep if rule["mode"] == "allow" else ~keep


def prepare(args):
    card_bytes = args.card.read_bytes()
    card = critic.read_json(card_bytes.decode("utf-8-sig"))
    spec = StrategySpec.from_dict(card)
    data_hash = sha256(args.data.read_bytes()).hexdigest()
    bars, _ = load_ohlcv(args.data, timestamp_unit=args.timestamp_unit, tz="UTC")
    costs = {**_read_config(args.costs), "periods_per_year": args.periods_per_year}
    identity = {"card_sha256": sha256(card_bytes).hexdigest(), "data_sha256": data_hash,
                "initial_capital": args.capital, "cost_config": costs,
                "synthetic": "synthetic" in args.data.stem.lower()}
    return spec, bars, costs, identity


def simulate(spec, bars, costs, capital, features=None, rule=None):
    mask = entry_mask(rule, features, spec.entry.get("side", "long"))
    return run_backtest(spec, bars, costs, initial_capital=capital, entry_mask=mask)


def backtest(spec, bars, costs, capital):
    """Stage A runs the development slices. It never retrieves the test split."""
    stages = {}
    for name in ("train", "validation"):
        split = get_split(bars, name)
        trades, equity = simulate(spec, split, costs, capital)
        stages[name] = (split, trades, equity, entry_features(split))
    return stages


def evidence_packet(stages, identity):
    """Stage B assembles only evidence available before the rule is frozen."""
    rows = {name: observations(trades, features) for name, (_, trades, _, features) in stages.items()}
    edges = bucket_edges(rows["train"])
    return {
        "schema": "entry_filter_review_v1",
        "identity": identity,
        "bucket_edges": edges,
        "splits": {name: {
            **split_summary(trades, equity),
            "breakdowns": breakdowns(rows[name], edges),
        } for name, (_, trades, equity, _) in stages.items()},
        "decision_tree_leaf": losing_tree_leaf(rows["train"]),
    }


def fallback_reply(packet):
    train = packet["splits"]["train"]
    hours = train["breakdowns"]["hour_of_day"]
    good = [hour for hour, row in hours.items()
            if row["fills"] >= MIN_VALIDATION_FILLS and row["mean_r"] is not None and row["mean_r"] > 0]
    weak = [hour for hour, row in hours.items()
            if row["mean_r"] is not None and row["mean_r"] < 0]
    if good and weak:
        cited = [{"path": f"splits.train.breakdowns.hour_of_day.{hour}.mean_r",
                  "value": hours[hour]["mean_r"]} for hour in good + weak]
        return {
            "weaknesses": [{"summary": "Net expectancy differs across UTC entry hours.", "evidence": cited}],
            "proposals": [{"summary": "Keep UTC entry hours with positive training expectancy.",
                           "evidence": cited, "rule": {"kind": "hour_set", "mode": "allow",
                                                       "hours": list(map(int, good))}}],
        }
    value = train["fills"]
    return {"weaknesses": [{"summary": "Training evidence did not yield an hour filter.",
                            "evidence": [{"path": "splits.train.fills", "value": value}]}], "proposals": []}


def prompt_text(packet):
    return (system_prompt() + "\n## Evidence packet\n\n```json\n"
            + json.dumps(packet, indent=2, allow_nan=False) + "\n```\n")


def system_prompt():
    return PROMPT + "\n## Response schema\n\n```json\n" + json.dumps(response_schema(), indent=2) + "\n```\n"


def critique(packet, out, *, auto=False):
    """Stage C writes the prompt, validates the saved reply or uses the offline rule."""
    write_atomic(out / "critic_prompt.md", prompt_text(packet))
    response_path = out / "critic_response.json"
    source = "file_handoff"
    if auto and not response_path.exists():
        key = os.getenv("ANTHROPIC_API_KEY")
        model = os.getenv("CRITIC_MODEL", "").strip()
        if not key or not model:
            raise ValueError("--auto requires ANTHROPIC_API_KEY and CRITIC_MODEL")
        write_atomic(response_path, critic.fetch_reply(key, model, packet, system=system_prompt()))
        source = "anthropic_api"
    if response_path.exists():
        text = response_path.read_text(encoding="utf-8-sig")
        status = None
    else:
        text = json.dumps(fallback_reply(packet), allow_nan=False)
        source = "rule_based_fallback"
        status = "pending"
    result = critic.check_reply(text, packet)
    result.update(source=source, llm_status=status or result["status"])
    save_json(out / "critic_validated.json", result)
    return result


def adoption_gates(base, candidate):
    mean = candidate["mean_r"]
    pf = candidate["profit_factor"]
    return {
        "minimum_fills": candidate["fills"] >= MIN_VALIDATION_FILLS,
        "positive_mean_r": mean is not None and mean > 0,
        "higher_mean_r": mean is not None and base["mean_r"] is not None and mean > base["mean_r"],
        "higher_net_pnl": candidate["net_pnl"] > base["net_pnl"],
        "profit_factor": pf is not None and base["profit_factor"] is not None
        and float(pf) > max(1, float(base["profit_factor"])),
    }


def select_proposal(spec, costs, stages, packet, review):
    """Replay every validated proposal on validation and rank the passing rules."""
    capital = packet["identity"]["initial_capital"]
    val, _, _, features = stages["validation"]
    baseline = packet["splits"]["validation"]
    trials = []
    for proposal in review.get("accepted", {}).get("proposals", []):
        summary = split_summary(*simulate(spec, val, costs, capital, features, proposal["rule"]))
        gates = adoption_gates(baseline, summary)
        trials.append({"rule": proposal["rule"], "summary": summary, "gates": gates,
                       "passed": all(gates.values())})
    passed = [trial for trial in trials if trial["passed"]]
    selection = max(passed, key=lambda trial: (trial["summary"]["mean_r"], trial["summary"]["net_pnl"])) if passed else None
    return trials, selection


def improve(spec, bars, costs, stages, packet, review, out):
    """Stage D validates proposals and persists the decision before reading test."""
    identity = packet["identity"]
    capital = identity["initial_capital"]
    baseline = packet["splits"]["validation"]
    trials, selection = select_proposal(spec, costs, stages, packet, review)
    rule = selection["rule"] if selection else None
    frozen = {"identity": identity, "rule": rule, "adopted": selection is not None,
              "review_sha256": sha256(json.dumps(review, sort_keys=True).encode()).hexdigest()}
    freeze_path = out / "frozen_rule.json"
    if freeze_path.exists() and load_json(freeze_path) != frozen:
        raise ValueError("A different, previously frozen run already occupies this output directory")
    save_json(freeze_path, frozen)
    write_atomic(out / "trials.jsonl", "".join(json.dumps(t, allow_nan=False) + "\n" for t in trials))
    if (out / "test_access.json").exists():
        raise ValueError("The test split has already been read for this output directory")
    test = get_split(bars, "test", access_dir=out)
    test_features = entry_features(test)
    test_baseline = simulate(spec, test, costs, capital)
    test_selected = simulate(spec, test, costs, capital, test_features, rule)
    stressed = simulate(spec, test, stress_config(costs), capital, test_features, rule)
    val_filtered = trials[0]["summary"] if trials else baseline
    if selection:
        val_filtered = selection["summary"]
    result = {
        "identity": identity, "adopted": selection is not None, "selected_rule": rule,
        "training": packet["splits"]["train"],
        "validation_baseline": baseline, "validation_filtered": val_filtered,
        "validation_selected": selection["summary"] if selection else baseline,
        "test_baseline": split_summary(*test_baseline), "test_selected": split_summary(*test_selected),
        "cost_stress": split_summary(*stressed), "trials": trials,
        "critic": {"source": review["source"], "llm_status": review["llm_status"],
                   "rejections": review["rejections"], "accepted": review.get("accepted", {})},
    }
    pd.concat([
        *(trades.assign(split=name) for name, (_, trades, _, _) in stages.items()),
        test_baseline[0].assign(split="test"), test_selected[0].assign(split="test_selected"),
        stressed[0].assign(split="cost_stress"),
    ], ignore_index=True).to_csv(out / "trades.csv", index=False)
    return result


def render_report(result, out):
    banner = f"<p><strong>{SYNTHETIC_LABEL}</strong></p>" if result["identity"]["synthetic"] else ""
    status = result["critic"]["llm_status"]
    badge = ("pending (prompt written to <code>runs/latest/critic_prompt.md</code>)"
             if status == "pending" and out == DEFAULT_OUT else
             'pending (prompt written to <a href="critic_prompt.md">critic_prompt.md</a>)'
             if status == "pending" else escape(status))
    cards = "".join(mean_r_card(label, result[key]["mean_r_ci"]) for label, key in (
        ("Validation baseline", "validation_baseline"), ("Validation filtered", "validation_filtered"),
        ("Test baseline", "test_baseline"), ("Test selected", "test_selected"), ("Cost stress", "cost_stress"),
    ))
    decision = "Filter adopted on validation" if result["adopted"] else "Baseline retained on validation"
    errors = "".join(f"<li>{escape(reason)}</li>" for reason in result["critic"]["rejections"])
    review = "".join(
        f"<h3>{label}</h3><ul>"
        + "".join(f'<li>{escape(item["summary"])} <small>'
                  + ", ".join(f'<code>{escape(e["path"])}</code>' for e in item["evidence"]) + "</small></li>"
                  for item in items)
        + "</ul>"
        for key, label in (("weaknesses", "Weaknesses"), ("proposals", "Proposed filters"))
        if (items := result["critic"]["accepted"].get(key))
    )
    html = (
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>Strategy backtest and critique</title><style>'
        'body{font:16px/1.5 system-ui,sans-serif;margin:3rem auto;max-width:66rem;padding:0 1rem}'
        '.card{padding:1rem;border:1px solid #ccd6df;border-radius:8px}section{display:grid;gap:1rem;'
        'grid-template-columns:repeat(auto-fit,minmax(17rem,1fr))}</style></head><body><main>'
        f'<h1>Strategy backtest and critique</h1>{banner}<p><strong>LLM critique: {badge}</strong></p>'
        f'<p>Critic source: <code>{escape(result["critic"]["source"])}</code></p><h2>{decision}</h2>'
        f'<p>Selected filter <code>{escape(json.dumps(result["selected_rule"]))}</code></p>'
        f'<section>{cards}</section>{review}'
        + (f'<h3>Rejected critique items</h3><ul>{errors}</ul>' if errors else "")
        +
        '<p><a href="improve_result.json">Replay results and validation gates</a> · '
        '<a href="critic_packet.json">Evidence packet</a></p></main></body></html>\n'
    )
    write_atomic(out / "report.html", html)


def execute(args):
    """Run the named stage or the complete pipeline using the normal engine."""
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with _access_lock(out / ".pipeline.lock"):
        result_path = out / "improve_result.json"
        if args.command == "critique":
            packet = load_json(out / "critic_packet.json")
            packet.pop("post_freeze", None)
            critique(packet, out, auto=args.auto)
            return
        spec, bars, costs, identity = prepare(args)
        packet_path = out / "critic_packet.json"
        if packet_path.exists() and load_json(packet_path)["identity"] != identity:
            raise ValueError("Output directory already contains evidence for different inputs or settings")
        if result_path.exists():
            raise ValueError("This run is finalized. Use critique to check a saved reply or a fresh output directory for a new run.")
        stages = backtest(spec, bars, costs, args.capital)
        if args.command == "backtest":
            save_json(out / "backtest.json", {name: split_summary(trades, equity)
                                             for name, (_, trades, equity, _) in stages.items()})
            return
        packet = evidence_packet(stages, identity)
        save_json(packet_path, packet)
        if args.command == "evidence":
            return
        review = critique(packet, out, auto=args.auto)
        result = improve(spec, bars, costs, stages, packet, review, out)
        # Omit post-freeze evidence from the handoff prompt and review.
        packet["post_freeze"] = {name: result[name]["mean_r_ci"] for name in (
            "validation_filtered", "test_baseline", "test_selected", "cost_stress",
        )}
        save_json(packet_path, packet)
        render_report(result, out)
        save_json(result_path, result)
    print(out / "report.html")
