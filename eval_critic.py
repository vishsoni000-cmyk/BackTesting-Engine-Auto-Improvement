"""Evaluate the critic against weaknesses planted in synthetic engine journals."""

import argparse
from dataclasses import dataclass
import json
import os
from statistics import mean

import critic
from tests.critic_eval.cases import CASES

EVAL_DIR = critic.ROOT / "tests" / "critic_eval"


@dataclass(frozen=True)
class Score:
    status: str
    cited: frozenset[str]
    recall: float
    rejection_count: int


def score_reply(text, packet, trades, required_paths):
    validation = critic.check_reply(text, packet, trades)
    reply = validation["response"]
    weaknesses = reply.get("weaknesses") if isinstance(reply, dict) else None
    cited = set()
    known = dict(critic.leaves(packet))
    if isinstance(weaknesses, list):
        for weakness in weaknesses:
            evidence = weakness.get("evidence") if isinstance(weakness, dict) else None
            if isinstance(evidence, list):
                for item in evidence:
                    if not isinstance(item, dict) or not isinstance(item.get("path"), str):
                        continue
                    key = item["path"]
                    value, reference = item.get("value"), known.get(key)
                    if critic.numeric(value) and critic.numeric(reference) and critic.matches(value, reference):
                        cited.add(key)
    required = set(required_paths)
    hits = frozenset(cited & required)
    return Score(validation["status"], hits, len(hits) / len(required), len(validation["rejections"]))


def reply_files(case_name, folder):
    numbered = [folder / f"{case_name}.{i}.json" for i in range(1, 4)]
    if not numbered[0].exists():
        numbered[0] = folder / f"{case_name}.json"
    return [path for path in numbered if path.exists()]


def case_system_prompt(packet):
    if packet.get("schema") == "entry_filter_review_v1":
        path = critic.ROOT / "examples" / "planted_flaw" / "critic_prompt.md"
        return path.read_text(encoding="utf-8").partition("\n## Evidence packet\n")[0].rstrip()
    return (critic.ROOT / "critic_prompt.md").read_text(encoding="utf-8-sig").rstrip()


def emit_prompt(case_name, packet):
    folder = EVAL_DIR / "out"
    folder.mkdir(parents=True, exist_ok=True)
    prompt = case_system_prompt(packet)
    payload = json.dumps(packet, indent=2, ensure_ascii=False, allow_nan=False)
    path = folder / f"{case_name}_prompt.md"
    path.write_text(f"{prompt.rstrip()}\n\n## Journal packet\n\n```json\n{payload}\n```\n", encoding="utf-8")
    print(path)


def agreement(scores, required_paths):
    if len(scores) < 2:
        return None
    common = frozenset.intersection(*(score.cited for score in scores))
    return len(common) / len(required_paths)


def display_rate(rate):
    return "n/a" if rate is None else f"{rate:.3f}"


def print_summary(results):
    print()
    print(f"{'Case':24} {'Runs':>4} {'Validated':>9} {'Rejected':>8} {'Validator errors':>16}"
          f" {'Mean recall':>11} {'Agreement':>9}")
    recalls = []
    for case, scores in results:
        rejected = sum(score.status == "rejected" for score in scores)
        errors = sum(score.rejection_count for score in scores)
        recall = mean(score.recall for score in scores) if scores else None
        if recall is not None:
            recalls.append(recall)
        print(f"{case.name:24} {len(scores):4} {len(scores) - rejected:9} {rejected:8} {errors:16}"
              f" {display_rate(recall):>11} {display_rate(agreement(scores, case.required_paths)):>9}")
    print(f"Mean recall across scored cases = {display_rate(mean(recalls) if recalls else None)}")


def write_score(results):
    cases = {
        case.name: {"runs": len(scores), "recall": mean(score.recall for score in scores) if scores else None,
                    "agreement": agreement(scores, case.required_paths),
                    "validated_runs": sum(score.status == "validated" for score in scores)}
        for case, scores in results
    }
    recalls = [case["recall"] for case in cases.values() if case["recall"] is not None]
    payload = {
        "scored": bool(recalls), "source": "replies", "number_of_runs": sum(c["runs"] for c in cases.values()),
        "overall_mean_recall": mean(recalls) if recalls else None, "cases": cases,
    }
    if not recalls:
        payload["reason"] = "no replies in tests/critic_eval/replies/"
    path = EVAL_DIR / "out" / "score.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--emit-prompts", action="store_true", help="write the review prompts")
    modes.add_argument("--score", action="store_true", help="score saved JSON replies")
    modes.add_argument("--auto", action="store_true", help="request one reply per case via the critic")
    args = parser.parse_args()
    if args.auto:
        key = os.getenv("ANTHROPIC_API_KEY")
        model = os.getenv("CRITIC_MODEL", "").strip()
        if not key or not model:
            parser.error("--auto requires ANTHROPIC_API_KEY and CRITIC_MODEL")

    results = []
    for case in CASES:
        paths = reply_files(case.name, EVAL_DIR / "replies") if args.score else []
        if args.score and not paths:
            print(f"{case.name} | missing replies")
            results.append((case, []))
            continue

        packet, trades = case.build_evidence()
        if args.emit_prompts:
            emit_prompt(case.name, packet)
            continue

        if args.auto:
            replies = [("auto", critic.fetch_reply(key, model, packet, system=case_system_prompt(packet)))]
        else:
            replies = [(path.name, path.read_text(encoding="utf-8-sig")) for path in paths]

        scores = []
        for label, reply in replies:
            score = score_reply(reply, packet, trades, case.required_paths)
            scores.append(score)
            hits = ", ".join(path for path in case.required_paths if path in score.cited)
            print(f"{case.name} | {label} | {score.status} | validator errors={score.rejection_count}"
                  f" | recall={score.recall:.3f} | cited={hits or '(none)'}")
        results.append((case, scores))
    if results:
        print_summary(results)
    if args.score:
        write_score(results)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"Error: {exc}") from exc
