"""Join the motion test and the spring-loaded button test without changing their scores."""

from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parent
TASKS = ("walk", "run", "weight_shift", "button")
ROUNDS = range(16_000, 320_001, 16_000)


def read(path):
    return json.loads(path.read_text())


def score(number):
    file = f"round-{number:06d}.json"
    tracking = read(ROOT / "tracking" / file)
    assert tracking["round"] == number
    assert set(tracking["groups"]) == set(TASKS)
    assert len(tracking["clips"]) == len({row["clip_id"] for row in tracking["clips"]}) == 48
    buttons = []
    for side in ("button-press", "button-press-mirrored"):
        report = read(ROOT / side / file)
        assert report["round"] == number and len(report["clips"]) == 4
        assert report["success"] == sum(row["success"] for row in report["clips"])
        buttons.extend(report["clips"])
    assert len({row["clip_id"] for row in buttons}) == 8
    groups = tracking["groups"]
    rates = [groups[task]["complete"] / groups[task]["total"] for task in TASKS[:3]]
    rates.append(sum(row["success"] for row in buttons) / len(buttons))
    return {
        "round": number, "checkpoint": tracking["checkpoint"], "groups": groups,
        "button_success": sum(row["success"] for row in buttons), "button_total": len(buttons),
        "button_trigger": sum(row["trigger"] for row in buttons), "buttons": buttons,
        "minimum_task_rate": min(rates), "mean_task_rate": mean(rates),
        "macro_return": mean(groups[task]["return"] for task in TASKS),
    }


def rank_key(row):
    return row["minimum_task_rate"], row["mean_task_rate"], row["macro_return"], -row["round"]


def main():
    ranking = sorted(map(score, ROUNDS), key=rank_key, reverse=True)
    metrics = {
        "criterion": [
            "minimum of walk, run, shift and physical button task completion rates",
            "mean of those four task completion rates",
            "mean normalized tracking return across four groups",
            "earlier checkpoint if tied",
        ],
        "results": ranking,
        "physical_button_success_by_scenario": dict(Counter(
            row["scenario"] for report in ranking for row in report["buttons"] if row["success"]
        )),
    }
    (ROOT / "ranking.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    with (ROOT / "ranking.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("rank", "round", "walk_complete", "run_complete", "shift_complete",
                         "button_motion_complete", "button_success", "button_triggers",
                         "tracking_return", "walk_return", "run_return", "shift_return", "button_return"))
        for rank, row in enumerate(ranking, 1):
            groups = row["groups"]
            writer.writerow([
                rank, row["round"], *[f'{groups[k]["complete"]}/{groups[k]["total"]}' for k in TASKS],
                f'{row["button_success"]}/{row["button_total"]}',
                f'{row["button_trigger"]}/{row["button_total"]}',
                f'{row["macro_return"]:.6f}', *[f'{groups[k]["return"]:.6f}' for k in TASKS],
            ])
    for row in ranking[:5]:
        print(row["round"], row["button_success"], round(row["macro_return"], 5))


if __name__ == "__main__":
    main()
