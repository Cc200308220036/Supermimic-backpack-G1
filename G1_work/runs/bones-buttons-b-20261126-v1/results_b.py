"""按同种子同参考比较，候选登记只使用调参和历史动作。"""

from collections import defaultdict
from pathlib import Path
from statistics import mean

from data_tools.fs2_motions import records
from evaluation.fs3_results import FS0, P5, SEEDS, historical, natural_summary, pairing, report_path
from evaluation.fs3_frame_report import PREVIOUS, ankle_metrics, previous_report
from training.fs3_data import RELEASE
from training.p4_config import put_json
from run_b import ROOT, RUN, INIT, MID, FINAL, read


def report(suite, seed, checkpoint):
    return report_path(RUN / "eval", suite, seed, checkpoint)


def comparison(suite, seed, model):
    from button_comparison import summarize
    source = RUN / "tuning-buttons.jsonl" if suite.startswith("tuning") else RELEASE / "release/button-actions.jsonl"
    rows = {r["stable_id"]: r for r in records(source)}
    path = RUN / f"pairs-{suite}-{model.name}-{seed}.json"
    put_json(path, summarize(report(suite, seed, INIT), report(suite, seed, model), rows))
    return str(path)


def select():
    protocol = read(FS0)
    rules = protocol["new_natural_long_walk"]
    source = {r["stable_id"]: tuple(r["original_take_key"]) for r in records(RUN / "tuning-buttons.jsonl")}
    models, ranks = {}, {}
    for model in (INIT, MID, FINAL):
        seeds = {}
        for seed in SEEDS:
            buttons = read(report("tuning-buttons", seed, model))
            wrist = defaultdict(list)
            assert {r["clip_id"] for r in buttons["episodes"]} == set(source)
            for row in buttons["episodes"]:
                wrist[source[row["clip_id"]]].append(row["wrist_pelvis_mean_error_m"])
            walk = report("tuning", seed, model)
            seeds[str(seed)] = {
                "history": historical(report("old", seed, model), report("a022", seed, model), protocol),
                "walk": natural_summary(walk, rules),
                "paired_p5": pairing(previous_report(P5, "tuning", seed), walk, seed,
                                     rules["paired_p5_acceptance"]),
                "buttons": {"complete": buttons["complete"], "wrist_m": mean(map(mean, wrist.values()))},
                "a022_ankles": ankle_metrics(report("a022", seed, model)),
                "button_comparison": comparison("tuning-buttons", seed, model) if model != INIT else None,
            }
        models[str(model)] = seeds
        nominal = seeds["42"]["history"]
        ranks[str(model)] = [
            int(nominal["old_pass"]) + int(nominal["a022_pass"]),
            sum(s["walk"]["absolute_pass"] + s["paired_p5"]["paired_pass"] for s in seeds.values()),
            min(s["buttons"]["complete"] for s in seeds.values()),
            min(s["walk"]["natural_within_bounds"] for s in seeds.values()),
            min(s["walk"]["natural"] for s in seeds.values()),
            -mean(s["buttons"]["wrist_m"] for s in seeds.values()),
        ]
    pick = max((MID, FINAL), key=lambda m: ranks[str(m)])
    put_json(RUN / "selection.json", {
        "selected": str(pick), "actor": str(pick / "actor.pt"), "ranks": ranks, "evaluations": models,
        "rule": "在 B 的两份快照中依次比较名义旧动作与 A022 达成项数、两种子长走绝对与 P5 成对达成项数、较低种子按键完成数、较低种子长走误差内完成数及自然完成数、按原始录制等权的手腕相对骨盆均差，平局取较早轮。"
    })


def finish():
    pick = Path(read(RUN / "selection.json")["selected"])
    protocol = read(FS0)
    rules = protocol["new_natural_long_walk"]
    summary = {}
    for seed in SEEDS:
        walk = report("test", seed, pick)
        a022 = RUN / "eval" / ("video-a022" if seed == 42 else "exact-a022-43") / ("B-" + pick.name) / "report.json"
        old = RUN / f"eval/exact-old-{seed}" / ("B-" + pick.name) / "report.json"
        summary[str(seed)] = {
            "buttons": comparison("test-buttons", seed, pick),
            "walk": natural_summary(walk, rules),
            "paired_p5": pairing(report_path(PREVIOUS / "eval-test", "test", seed, P5), walk,
                                 seed, rules["paired_p5_acceptance"]),
            "history": historical(old, a022, protocol), "a022_ankles": ankle_metrics(a022),
        }
    reload = read(RUN / "reload-B/reload.json")
    assert Path(reload["checkpoint"]) == pick and reload["saved_pid"] != reload["process_id"]
    assert set(reload["new_optimizer_steps"].values()) == {0} and reload["new_replay_transitions"] == 0
    put_json(RUN / "independent-results.json", {"selected": str(pick), "seeds": summary, "reload": reload})


def walk_comparisons():
    pick = Path(read(RUN / "selection.json")["selected"])
    for suite, models in [("tuning", (INIT, MID, FINAL)), ("test", (INIT, pick))]:
        for seed in SEEDS:
            data = {}
            for model in models:
                p = report(suite, seed, model)
                result = read(p)
                for r in result["episodes"]:
                    data.setdefault(r["clip_id"], {})[model.name] = {
                        k: r[k] for k in ("steps", "complete", "pelvis_mean_m", "pelvis_horizontal_mean_m",
                                          "pelvis_horizontal_final_m", "joint_mae_rad", "termination_terms")
                    } | {"ankles": ankle_metrics(p, r)["ankles"]}
            put_json(RUN / f"pairs-{suite}-walk-{seed}.json", data)


if __name__ == "__main__":
    finish()
    walk_comparisons()
