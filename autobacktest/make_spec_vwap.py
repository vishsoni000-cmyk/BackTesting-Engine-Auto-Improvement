import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent.parent
    for side, op in (("long", "cross_above"), ("short", "cross_below")):
        spec = {
            "instrument": "BTCUSDT",
            "market": "perp",
            "timeframe": "1h",
            "data_range": {"start": "2024-12-01", "end": "2026-10-31"},
            "entry": {
                "side": side,
                "mode": "all",
                "conditions": [{"left": {"ind": "ema", "n": 9}, "op": op,
                                "right": {"ind": "vwap"}}],
            },
            "exit": {
                "sl": {"unit": "indicator_pct", "ind": {"ind": "vwap"}, "value": 0.0033},
                "tp": {"unit": "r_multiple", "value": 2},
                "trailing": {"unit": "r_multiple", "activate_at_r": 1, "distance_r": 0.5},
                "time_stop": None,
            },
            "sizing": {"fixed_qty": 0.01},
            "session_filter": None,
            "max_positions": 1,
        }
        spec["sources"] = dict.fromkeys(spec, "user_stated")
        spec["sources"].update({
            "entry.mode": "default_assumed",
            "exit.trailing": "user_stated",
            "session_filter": "default_assumed",
        })
        (root / f"spec_vwap_{side}.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
