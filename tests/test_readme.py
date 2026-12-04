from pathlib import Path

from tools.check_links import check_links
from tools.update_readme_stats import END, ROWS, START, read, with_stats


ROOT = Path(__file__).resolve().parents[1]


def test_readme_and_release_links_are_tracked():
    errors = check_links(ROOT)
    assert not errors, "\n".join(errors)


def test_readme_numbers_match_generated_artifacts():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert readme == with_stats(readme, ROOT)
    block = readme.split(START)[1].split(END)[0]
    sources = {
        "btc": read(ROOT, "examples/last_run/btc_pipeline_result.json"),
        "planted": read(ROOT, "examples/planted_flaw/improve_result.json"),
    }
    for title, source, stage in ROWS:
        row = next(line for line in block.splitlines() if line.startswith(f"| {title} |"))
        _, _, fills, pnl, mean, interval, verdict, _ = (field.strip() for field in row.split("|"))
        replay = sources[source][stage]
        values = replay["mean_r_ci"]["block"]
        assert int(fills) == replay["fills"]
        assert float(pnl) == replay["net_pnl"]
        assert (None if mean == "—" else float(mean)) == values["mean"]
        bounds = [None, None] if interval == "—" else [float(x) for x in interval[1:-1].split(",")]
        assert bounds == [values["ci_low"], values["ci_high"]]
        assert verdict == replay["mean_r_ci"]["verdict"]
    null = read(ROOT, "examples/planted_flaw/null_control.json")
    assert f"{null['false_adoptions']} of {null['number_of_runs']}" in block
    score = read(ROOT, "tests/critic_eval/out/score.json")
    if score["scored"]:
        assert f"{score['overall_mean_recall']} across {score['number_of_runs']}" in block
    else:
        assert f"not yet scored ({score['reason']})" in block
