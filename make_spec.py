import json

spec = {
    "instrument": "BTCUSDT",
    "market": "perp",
    "timeframe": "1h",
    "data_range": {"start": "2024-12-01", "end": "2026-10-31"},
    "entry": {"side": "long", "mode": "all", "conditions": [{
        "left": {"ind": "sma", "n": 20},
        "op": "cross_above",
        "right": {"ind": "sma", "n": 50},
    }]},
    "exit": {"sl": {"unit": "pct", "value": 0.02},
             "tp": {"unit": "pct", "value": 0.04},
             "trailing": None, "time_stop": 48},
    "execution": {"entry": "taker", "exit": "taker"},
    "sizing": {"fixed_qty": 0.01},
    "session_filter": None,
    "max_positions": 1,
}

def paths(o, p=""):
    out = []
    if isinstance(o, dict):
        for k, v in o.items():
            q = f"{p}.{k}" if p else k
            out.append(q); out += paths(v, q)
    elif isinstance(o, list):
        for i, v in enumerate(o):
            q = f"{p}[{i}]"
            out.append(q); out += paths(v, q)
    return out

spec["sources"] = dict.fromkeys(paths(spec), "user_stated")
json.dump(spec, open("spec.json", "w"), indent=2)
print("spec.json written")