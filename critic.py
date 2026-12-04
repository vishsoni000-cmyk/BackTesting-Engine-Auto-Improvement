"""Build, validate and render a packet-based review of a strategy journal."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
from html import escape
import json
import math
import operator
import os
from pathlib import Path
import random
import re
import statistics
import sys
from urllib import request
from urllib.error import URLError

sys.dont_write_bytecode = True
from cost_stress import classify_exit, cost_stress, execution_realism, mean, payoff

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "runs" / "latest"
FIELDS = ["direction", "range_pct", "volume_ratio", "entry_hour_utc", "entry_dow"]
FORBIDDEN = ["mfe", "mae", "hold", "R", "net", "gross", "exit", "exit_price", "fees"]
TRIAL_NOTE = ("number of strategy variants tried on this data is not recorded; "
              "treat any positive finding as possibly selected from many trials")
OPS = {">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le, "==": operator.eq}
NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
TEXT_NUMBER = re.compile(r"(?<![\w.])[+-]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?")
PREVIEW = "in-sample preview, NOT evidence"


def load_run(html):
    marker = "const runs="
    start = html.index(marker) + len(marker)
    runs, _ = json.JSONDecoder().raw_decode(html[start:].lstrip())
    return runs[0]


def utc(value):
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.utcoffset() is None:
        raise ValueError(f"Missing timezone in {value}")
    return stamp.astimezone(timezone.utc)


def trade_statistics(trades):
    n = len(trades)
    result = {"trades_have": n}
    for key in ("net", "gross"):
        values = [t[key] for t in trades]
        # Restart the generator to resample identical trade indices for both series.
        rng = random.Random(7)
        ci = [None, None]
        if n:
            means = sorted(math.fsum(rng.choices(values, k=n)) / n for _ in range(20000))
            ci = []
            for q in (.025, .975):
                pos = (len(means) - 1) * q
                lo = int(pos)
                ci.append(means[lo] + (pos - lo) * (means[lo + 1] - means[lo]))
        sd = statistics.stdev(values) if n > 1 else None
        result[key + "_expectancy"] = mean(values)
        result[key + "_expectancy_ci95"] = ci
        result[key + "_t_stat"] = mean(values) / (sd / math.sqrt(n)) if sd else None
    multiples = [t["R"] for t in trades if t.get("R") is not None]
    sd_r = statistics.stdev(multiples) if len(multiples) > 1 else None
    result.update(sd_R=sd_r, trades_with_R=len(multiples))
    result["trades_needed_for_0.1R"] = (2.8 * sd_r / .1) ** 2 if sd_r is not None else None
    return result


def outcomes(group):
    nets = [t["net"] for t in group]
    ratio = payoff(nets)
    return {"realized_payoff": ratio, "break_even_win_pct": 100 / (1 + ratio) if ratio is not None else None,
            "actual_win_pct": 100 * sum(v > 0 for v in nets) / len(nets) if nets else None}


def build_packet(run):
    trades = run["trades"]
    stress = cost_stress(trades, None, None)
    rows, aggregate, _ = execution_realism(trades)
    exits, sides, months = defaultdict(list), defaultdict(list), defaultdict(list)
    for t in trades:
        exits[classify_exit(t)[0]].append(t)
        sides[t["direction"]].append(t)
        months[utc(t["exit"]).strftime("%Y-%m")].append(t["net"])
    realism = {row["Exit type"].lower(): {**row, **outcomes(exits[row["Exit type"]])} for row in rows}
    directions = {}
    for side in sorted(set(sides) | {"Long", "Short"}):
        group = sides[side]
        directions[side] = {"trades": len(group), "win_pct": outcomes(group)["actual_win_pct"],
                            "gross": math.fsum(t["gross"] for t in group),
                            "net": math.fsum(t["net"] for t in group),
                            "expectancy_R": mean(t.get("R") for t in group)}
    return {"meta": {k: run.get(k) for k in ("strategy", "symbol", "first", "last", "bars", "capital",
                                              "data_hash", "git_sha", "engine_version", "execution")},
            "metrics": run["metrics"], "cost_stress": {"rows": stress["rows"],
            "break_even_fee_bps": stress["break_even_bps"]}, "execution_realism": {**realism, "overall": aggregate},
            "statistics": trade_statistics(trades), "long_short": directions,
            "monthly": {m: {"trades": len(v), "net": math.fsum(v)} for m, v in sorted(months.items())},
            "engine_review": run["review"], "allowed_rule_fields": FIELDS, "forbidden_rule_fields": FORBIDDEN,
            "trial_note": TRIAL_NOTE}


def numeric(value):
    return type(value) in (int, float) and abs(value) <= sys.float_info.max


def leaves(value, path=""):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from leaves(item, f"{path}.{key}" if path else key)
    elif isinstance(value, list):
        for i, item in enumerate(value):
            yield from leaves(item, f"{path}[{i}]")
    else:
        yield path, value


def matches(value, reference):
    return abs(value - reference) <= (abs(reference) * .005 if reference else 1e-9)


def parse_rule(rule):
    clauses, errors = [], []
    for part in re.split(r"\s+AND\s+", rule.strip()):
        bad = set(re.findall(r"\b[A-Za-z_]\w*\b", part)).intersection(FORBIDDEN)
        if bad:
            errors.append("look-ahead field: " + ", ".join(sorted(bad)))
            continue
        if re.fullmatch(r'direction\s*==\s*"Long"', part):
            clauses.append(("direction", operator.eq, "Long"))
            continue
        match = re.fullmatch(rf"([A-Za-z_]\w*)\s*(>=|<=|==|>|<)\s*({NUMBER})", part)
        if not match or match[1] not in FIELDS[1:] or not numeric(float(match[3])):
            errors.append(f"Invalid rule clause: {part}")
            continue
        clauses.append((match[1], OPS[match[2]], float(match[3])))
    return clauses, errors


def keeps(trade, clauses):
    for key, op, threshold in clauses:
        if key in ("entry_dow", "entry_hour_utc"):
            stamp = utc(trade["entry"])
            value = stamp.hour if key == "entry_hour_utc" else stamp.weekday()
        else:
            value = trade.get(key)
        if value is None or not op(value, threshold):
            return False
    return True


# Each metric fixes the evidence source, unit, benchmark and report wording.
HEADLINES = {
    "closed_net_pnl": ("metrics.Account.Closed net P&L", "Closed net P&L", {
        "< 0": "The strategy lost money after costs.",
        "> 0": "The strategy was profitable after costs.",
        "== 0": "The strategy broke even after costs.",
    }),
    "marked_net_pnl": ("metrics.Account.Net P&L", "Marked net P&L", {
        "< 0": "Marked net P&L was negative.",
        "> 0": "Marked net P&L was positive.",
        "== 0": "Marked net P&L was zero.",
    }),
}


def validate(response, packet, trades, initial_errors=()):
    errors, warnings, previews = list(initial_errors), [], []
    lookup = dict(leaves(packet))
    magnitudes = {abs(v) for v in lookup.values() if numeric(v)}

    def fields(obj, location, required):
        if not isinstance(obj, dict):
            errors.append(f"{location}: expected object")
            return {}
        for name in sorted(set(required) - obj.keys()):
            errors.append(f"{location}: missing {name}")
        for name in sorted(obj.keys() - set(required)):
            errors.append(f"{location}: unexpected {name}")
        return obj

    def array(obj, key, location):
        value = obj.get(key)
        if not isinstance(value, list):
            errors.append(f"{location}.{key}: expected array")
            return []
        return value

    def prose(obj, key, location):
        value = obj.get(key)
        if not isinstance(value, str):
            errors.append(f"{location}.{key}: expected text")
            return
        for token in TEXT_NUMBER.findall(value):
            if re.fullmatch(r"[+-]?\d|(?:19|20)\d\d", token):
                continue
            amount = abs(float(token.replace(",", "")))
            if not any(matches(amount, ref) for ref in magnitudes):
                errors.append(f"{location}.{key}: unsupported number {token}")

    def evidence(obj, location):
        items = array(obj, "evidence", location)
        if not items:
            errors.append(f"{location}: missing supporting evidence")
        for i, entry in enumerate(items):
            where = f"{location}.evidence[{i}]"
            entry = fields(entry, where, ("path", "value"))
            path, value = entry.get("path"), entry.get("value")
            if not numeric(value):
                errors.append(f"{where}: expected numeric value")
            if not isinstance(path, str) or path not in lookup:
                errors.append(f"{where}: unresolved packet path {path!r}")
            elif not numeric(lookup[path]):
                errors.append(f"{where}: {path} is not numeric")
            elif numeric(value) and not matches(value, lookup[path]):
                errors.append(f"{where}: {value} disagrees with {path} = {lookup[path]}")

    root = fields(response, "response", ("headline_facts", "weaknesses", "proposals", "verdict"))
    verified = []
    facts = array(root, "headline_facts", "response")
    if not facts:
        errors.append("At least one headline fact is required")
    for i, fact in enumerate(facts):
        loc = f"headline_facts[{i}]"
        item = fields(fact, loc, ("metric", "comparison", "path"))
        metric, comparison = item.get("metric"), item.get("comparison")
        if not isinstance(metric, str) or metric not in HEADLINES:
            errors.append(f"{loc}: unknown headline metric {metric!r}")
            continue
        path, label, sentences = HEADLINES[metric]
        if item.get("path") != path:
            errors.append(f"{loc}: {metric} requires evidence path {path}")
            continue
        if not isinstance(comparison, str) or comparison not in sentences:
            errors.append(f"{loc}: unsupported comparison {comparison!r} for {metric}")
            continue
        actual = lookup.get(path)
        if not numeric(actual):
            errors.append(f"{loc}: missing or non-numeric evidence at {path}")
            continue
        evidence_text = f"{label} was {actual:,.2f} USDT".replace("-", "−")
        if not OPS[comparison.split()[0]](actual, 0):
            errors.append(f"{loc}: {path} — {evidence_text}, so the proposed comparison {comparison} failed.")
            continue
        verified.append({"sentence": sentences[comparison], "path": path, "value": actual,
                         "comparison": comparison, "evidence": evidence_text})
    for i, weakness in enumerate(array(root, "weaknesses", "response")):
        loc = f"weaknesses[{i}]"
        item = fields(weakness, loc, ("claim", "severity", "evidence"))
        if item.get("severity") not in ("high", "medium", "low"):
            errors.append(f"{loc}: unknown severity")
        prose(item, "claim", loc)
        evidence(item, loc)
    proposals = array(root, "proposals", "response")
    if len(proposals) > 3:
        errors.append("More than 3 proposals")
    for i, proposal in enumerate(proposals):
        loc = f"proposals[{i}]"
        item = fields(proposal, loc, ("rationale", "expected_effect", "rule_dsl", "evidence"))
        for key in ("rationale", "expected_effect"):
            prose(item, key, loc)
        evidence(item, loc)
        if not isinstance(item.get("rule_dsl"), str):
            errors.append(f"{loc}.rule_dsl: expected text")
            continue
        clauses, problems = parse_rule(item["rule_dsl"])
        errors.extend(f"{loc}: {p}" for p in problems)
        if not problems:
            kept = [t["net"] for t in trades if keeps(t, clauses)]
            previews.append({"proposal_index": i, "label": PREVIEW, "kept_trades": len(kept),
                             "kept_net": math.fsum(kept)})
            if len(kept) < .4 * len(trades):
                warnings.append(f"{loc}: rule keeps fewer than 40% of baseline trades")
    verdict = fields(root.get("verdict"), "verdict", ("label", "reason"))
    prose(verdict, "reason", "verdict")
    label = verdict.get("label")
    if label not in ("REJECT", "INCONCLUSIVE", "PROMISING"):
        errors.append("Unknown verdict label")
    elif label == "PROMISING":
        lo, hi = packet["statistics"]["net_expectancy_ci95"]
        if lo is None or lo <= 0 <= hi:
            errors.append("PROMISING unsupported: net expectancy CI unavailable or includes 0")
    return {"response": response, "status": "rejected" if errors else "validated",
            "rejections": errors, "warnings": warnings, "previews": previews, "verified_facts": verified}


def html_value(value):
    if isinstance(value, dict):
        return "<dl>" + "".join(f"<dt>{escape(k)}</dt><dd>{html_value(v)}</dd>"
                                 for k, v in value.items()) + "</dl>"
    if isinstance(value, list):
        return "<ul>" + "".join(f"<li>{html_value(v)}</li>" for v in value) + "</ul>"
    return escape(str(value))


def render(html, result, review):
    status = result["status"]
    if status not in ("validated", "rejected"):
        raise ValueError("Unknown validation status")
    color = "#166534" if status == "validated" else "#991b1b"
    content = [f'<section id="ai-critic"><h2>AI critic</h2><strong style="background:{color};'
               f'color:white;padding:.2em .6em;border-radius:.4em">{status}</strong>']
    if status == "validated":
        content.append("<h3>Verified headline facts</h3>")
        for fact in result["verified_facts"]:
            content.append(f'<p><strong>{escape(fact["sentence"])}</strong> '
                           f'{escape(fact["evidence"])} '
                           f'(<code>{escape(fact["path"])}</code>, '
                           f'<code>{escape(fact["comparison"])}</code>).</p>')
    content.append("<h3>Qualitative interpretations</h3>")
    response = result["response"]
    if isinstance(response, dict):
        for key in ("verdict", "weaknesses", "proposals"):
            content.append(f"<h4>{key.capitalize()}</h4>")
            value = response.get(key)
            if key == "proposals" and isinstance(value, list):
                for i, item in enumerate(value):
                    content.append(f'<div class="cards"><div><h4>Proposal {i + 1}</h4>{html_value(item)}')
                    for p in result["previews"]:
                        if p["proposal_index"] == i:
                            content.append(f'<p>{escape(p["label"])}. Kept trades: {html_value(p["kept_trades"])}. '
                                           f'Kept net P&amp;L: {html_value(p["kept_net"])}</p>')
                    for warning in result["warnings"]:
                        if warning.startswith(f"proposals[{i}]:"):
                            content.append(f"<p><strong>Warning</strong> {escape(warning)}</p>")
                    content.append("</div></div>")
            else:
                content.append(html_value(value))
    else:
        content.append(html_value(response))
    if result["rejections"]:
        content.append('<div style="color:#dc2626"><h3>Rejections</h3>' + html_value(result["rejections"]) + "</div>")
    content.extend(["<h3>Rule-based review</h3>", html_value(review),
                    "<footer>AI critic runs offline through a validated JSON packet; it is not an in-engine LLM call.</footer></section>"])
    end = html.lower().index("</main>") + len("</main>")
    return html[:end] + "".join(content) + html[end:]


def write_text(name, text, exclusive=False):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / name
    if path.resolve().parent != OUTPUT_DIR or path.is_symlink() or (path.exists() and path.stat().st_nlink > 1):
        raise ValueError(f"Unsafe output path {path}")
    with path.open("x" if exclusive else "w", encoding="utf-8", newline="") as f:
        f.write(text)
    print(path.name)


def save_json(name, data):
    write_text(name, json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def read_json(text):
    def invalid(value):
        raise ValueError(f"Invalid JSON number {value}")

    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Duplicate JSON object key")
        return obj

    def finite(token):
        value = float(token)
        return value if math.isfinite(value) else invalid(token)

    return json.loads(text, parse_constant=invalid, parse_float=finite, object_pairs_hook=unique)


def pipeline_rule_error(rule):
    """Return the reason a pipeline rule falls outside the entry-filter DSL."""
    if not isinstance(rule, dict):
        return "expected a rule object"
    kind = rule.get("kind")
    mode = rule.get("mode")
    if kind == "feature":
        if (set(rule) == {"kind", "feature", "op", "threshold"}
                and rule["feature"] in ("volatility", "relative_volume")
                and isinstance(rule["op"], str) and rule["op"] in OPS
                and numeric(rule["threshold"])):
            return None
    elif kind == "hour_set":
        hours = rule.get("hours")
        if (set(rule) == {"kind", "mode", "hours"} and mode in ("allow", "skip")
                and isinstance(hours, list) and hours
                and all(type(hour) is int and 0 <= hour < 24 for hour in hours)
                and len(set(hours)) == len(hours)):
            return None
    elif kind == "side":
        if (set(rule) == {"kind", "mode", "side"} and mode in ("allow", "skip")
                and rule["side"] in ("long", "short")):
            return None
    elif kind == "regime_flag":
        if set(rule) == {"kind", "value"} and type(rule["value"]) is bool:
            return None
    return "rule does not match an allowed feature, hour-set, side or regime filter"


def validate_pipeline_reply(reply, packet):
    lookup = dict(leaves(packet))
    rejections = []
    valid = {"weaknesses": [], "proposals": []}
    if not isinstance(reply, dict) or set(reply) != set(valid):
        return valid, ["response must contain exactly weaknesses and proposals"]
    for field, accepted in valid.items():
        items = reply[field]
        if not isinstance(items, list):
            rejections.append(f"{field}: expected an array")
            continue
        for i, item in enumerate(items):
            path = f"{field}[{i}]"
            required = {"summary", "evidence"}
            if field == "proposals":
                required.add("rule")
            if (not isinstance(item, dict) or set(item) != required
                    or not isinstance(item["summary"], str) or not item["summary"].strip()
                    or not isinstance(item["evidence"], list) or not item["evidence"]):
                rejections.append(f"{path}: requires summary text and a nonempty evidence array"
                                  + (" plus a rule" if field == "proposals" else ""))
                continue
            old_count = len(rejections)
            for j, citation in enumerate(item["evidence"]):
                loc = f"{path}.evidence[{j}]"
                if (not isinstance(citation, dict) or set(citation) != {"path", "value"}
                        or not isinstance(citation["path"], str) or not numeric(citation["value"])):
                    rejections.append(f"{loc}: expected an evidence path and finite numeric value")
                    continue
                key = citation["path"]
                reference = lookup.get(key)
                if not numeric(reference):
                    rejections.append(f"{loc}: unresolved numeric evidence path {key!r}")
                elif not matches(citation["value"], reference):
                    rejections.append(f"{loc}: value disagrees with {key} = {reference}")
            if field == "proposals":
                reason = pipeline_rule_error(item["rule"])
                if reason:
                    rejections.append(f"{path}: {reason}")
            if len(rejections) == old_count:
                accepted.append(item)
    return valid, rejections


def check_reply(text, packet, trades=()):
    try:
        reply = read_json(text)
    except ValueError as exc:
        return {"response": text, "status": "rejected", "warnings": [], "previews": [],
                "rejections": [f"Invalid JSON: {exc}"]}
    if packet.get("schema") == "entry_filter_review_v1":
        valid, rejections = validate_pipeline_reply(reply, packet)
        return {"response": reply, "accepted": valid, "status": "rejected" if rejections else "validated",
                "rejections": rejections}
    return validate(reply, packet, trades)


def fetch_reply(key, model, packet, *, system=None):
    payload = {"model": model, "max_tokens": 4096,
               "system": system or (ROOT / "critic_prompt.md").read_text(encoding="utf-8-sig"),
               "messages": [{"role": "user", "content": json.dumps(packet, allow_nan=False)}]}
    req = request.Request("https://api.anthropic.com/v1/messages", data=json.dumps(payload).encode(),
                          headers={"x-api-key": key, "anthropic-version": "2023-06-01",
                                   "content-type": "application/json"}, method="POST")
    with request.urlopen(req, timeout=120) as resp:
        blocks = json.load(resp)["content"]
    return "".join(b["text"] for b in blocks if b["type"] == "text")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd in ("packet", "validate", "render", "auto"):
        args = sub.add_parser(cmd)
        args.add_argument("report", type=Path)
        if cmd in ("validate", "render"):
            args.add_argument("input", type=Path)
    args = parser.parse_args()
    html = args.report.read_bytes().decode("utf-8")
    run = load_run(html)
    output = args.report.stem + "-critic.html"
    if args.command == "render":
        result = read_json(args.input.read_text(encoding="utf-8-sig"))
        reply = result["response"]
        packet = build_packet(run)
        result = (check_reply(reply, packet, run["trades"]) if isinstance(reply, str)
                  else validate(reply, packet, run["trades"]))
        write_text(output, render(html, result, run["review"]), exclusive=True)
        return 0
    packet = build_packet(run)
    if args.command in ("auto", "packet"):
        save_json("critic_packet.json", packet)
    if args.command == "packet" or (args.command == "auto" and not os.getenv("ANTHROPIC_API_KEY")):
        template = (ROOT / "critic_prompt.md").read_text(encoding="utf-8-sig")
        write_text("critic_prompt.md", template + "\n\nEvidence packet\n\n```json\n"
                   + json.dumps(packet, indent=2, allow_nan=False) + "\n```\n")
        return 0
    if args.command == "auto":
        key = os.getenv("ANTHROPIC_API_KEY")
        model = os.getenv("CRITIC_MODEL", "").strip()
        if not model:
            raise ValueError("Set CRITIC_MODEL to the Anthropic model name before running auto.")
        reply = fetch_reply(key, model, packet)
        write_text("critic_response.json", reply)
    else:
        reply = args.input.read_text(encoding="utf-8-sig")
    result = check_reply(reply, packet, run["trades"])
    save_json("critic_validated.json", result)
    print("\n".join(result["rejections"]) or "PASS")
    if args.command == "auto":
        write_text(output, render(html, result, run["review"]), exclusive=True)
    return int(result["status"] == "rejected")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, URLError) as exc:
        sys.exit(f"Error: {exc}")
