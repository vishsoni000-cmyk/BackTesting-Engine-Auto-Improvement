"""Render the README results block from tracked pipeline and critic outputs."""

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
START = "<!-- STATS:START -->"
END = "<!-- STATS:END -->"
ROWS = (
    ("BTCUSDT training baseline", "btc", "training"),
    ("BTCUSDT validation baseline", "btc", "validation_baseline"),
    ("BTCUSDT test baseline", "btc", "test_baseline"),
    ("Planted validation baseline", "planted", "validation_baseline"),
    ("Planted validation filtered", "planted", "validation_filtered"),
    ("Planted test baseline", "planted", "test_baseline"),
    ("Planted test selected", "planted", "test_selected"),
    ("Planted cost stress", "planted", "cost_stress"),
)


def read(root, name):
    return json.loads((root / name).read_text(encoding="utf-8"))


def render_stats(root=ROOT):
    runs = {
        "btc": read(root, "examples/last_run/btc_pipeline_result.json"),
        "planted": read(root, "examples/planted_flaw/improve_result.json"),
    }
    null = read(root, "examples/planted_flaw/null_control.json")
    score = read(root, "tests/critic_eval/out/score.json")
    lines = [
        "| Replay | Closed fills | Net P&L | Mean net R | Block CI | Verdict |",
        "| --- | ---: | ---: | ---: | --- | --- |",
    ]
    for title, run, key in ROWS:
        replay = runs[run][key]
        intervals = replay["mean_r_ci"]
        block = intervals["block"]
        confidence = "—" if block["ci_low"] is None else f"[{block['ci_low']}, {block['ci_high']}]"
        mean = "—" if block["mean"] is None else str(block["mean"])
        lines.append(f"| {title} | {replay['fills']} | {replay['net_pnl']} | {mean} | {confidence} | {intervals['verdict']} |")
    lines.extend(["", f"Null-control false adoptions: {null['false_adoptions']} of {null['number_of_runs']}."])
    if score["scored"]:
        lines.append(f"LLM critic recall: {score['overall_mean_recall']} across {score['number_of_runs']} saved replies.")
    else:
        lines.append(f"LLM critic recall: not yet scored ({score['reason']})")
    return "\n".join(lines)


def with_stats(readme, root=ROOT):
    if readme.count(START) != 1 or readme.count(END) != 1 or readme.index(START) > readme.index(END):
        raise ValueError("README needs one ordered pair of statistics markers")
    return readme[:readme.index(START) + len(START)] + "\n\n" + render_stats(root) + "\n\n" + readme[readme.index(END):]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify that README results match their sources")
    args = parser.parse_args()
    path = ROOT / "README.md"
    current = path.read_text(encoding="utf-8")
    updated = with_stats(current)
    if args.check and updated != current:
        raise SystemExit("README results are stale. Run python tools/update_readme_stats.py")
    if not args.check and updated != current:
        path.write_text(updated, encoding="utf-8")


if __name__ == "__main__":
    main()
