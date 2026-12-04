"""Generate hourly random walks for the critic's planted and null controls."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from io import StringIO
from itertools import repeat
import json
from os import cpu_count
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CARD = ROOT / "strategies" / "planted_flaw_ema_cross.json"
PLANTED_HOUR = 12
HOURS = 23_040
EFFECT = 0.0025


def generate(seed, *, planted, effect=EFFECT):
    """Add drift during the holding bar of a qualifying long EMA crossover."""
    rng = np.random.default_rng(seed)
    stamps = pd.date_range("2024-01-01", periods=HOURS, freq="h", tz="UTC")
    increments = rng.choice([-0.028, 0.028], size=HOURS)
    openings, closings = np.empty(HOURS), np.empty(HOURS)
    opening = 100.0
    slow = opening
    above = False
    crossed = False
    for i, change in enumerate(increments):
        drift = effect * opening if planted and crossed and i % 24 == PLANTED_HOUR else 0.0
        close = opening + change + drift
        openings[i], closings[i] = opening, close
        # Match adjust=False EMA(2). EMA(1) is the close.
        slow = close if i == 0 else (2 / 3) * close + (1 / 3) * slow
        now_above = close > slow
        crossed = i >= 2 and now_above and not above
        above = now_above
        opening = close
    return pd.DataFrame({
        "timestamp": stamps, "open": openings, "high": np.maximum(openings, closings),
        "low": np.minimum(openings, closings), "close": closings,
        "volume": rng.uniform(800, 1200, HOURS),
    })


def write_walk(directory, seed, *, planted, effect=EFFECT):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"synthetic_{'planted' if planted else 'null'}_{seed}.csv"
    generate(seed, planted=planted, effect=effect).to_csv(path, index=False)
    return path


def replay(directory, seed, *, planted):
    from autobacktest.cli import main

    data = write_walk(directory, seed, planted=planted)
    main(["pipeline", "--card", str(CARD), "--data", str(data), "--out", str(directory)])
    return json.loads((directory / "improve_result.json").read_text(encoding="utf-8"))


def run_null(directory, seed, development_only):
    out = directory / f"null-{seed}"
    if not development_only:
        with redirect_stdout(StringIO()):
            result = replay(out, seed, planted=False)
        return {"seed": seed, "adopted": result["adopted"]}

    from autobacktest import pipeline

    data = write_walk(out, seed, planted=False)
    spec, bars, costs, identity = pipeline.prepare(SimpleNamespace(
        card=CARD, data=data, capital=10_000, periods_per_year=8760, costs="crypto", timestamp_unit=None,
    ))
    stages = pipeline.backtest(spec, bars, costs, identity["initial_capital"])
    packet = pipeline.evidence_packet(stages, identity)
    review = pipeline.critique(packet, out)
    _, selected = pipeline.select_proposal(spec, costs, stages, packet, review)
    return {"seed": seed, "adopted": selected is not None}


def null_control(directory, *, development_only=False):
    """Measure adoption, optionally stopping at the validation gate for tests."""
    with ProcessPoolExecutor(max_workers=min(4, cpu_count() or 1)) as pool:
        runs = list(pool.map(run_null, repeat(directory), range(1, 21), repeat(development_only)))
    return {"source": "synthetic_null_pipeline", "runs": runs, "number_of_runs": len(runs),
            "false_adoptions": sum(run["adopted"] for run in runs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("planted", "null"), default="planted")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--effect", type=float, default=EFFECT)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "latest")
    parser.add_argument("--null-control", action="store_true", help="run and score the complete null experiment")
    args = parser.parse_args()
    if args.null_control:
        score = null_control(args.out)
        path = args.out / "null_control.json"
        path.write_text(json.dumps(score, indent=2) + "\n", encoding="utf-8")
    else:
        path = write_walk(args.out, args.seed, planted=args.kind == "planted", effect=args.effect)
    print(path)


if __name__ == "__main__":
    main()
