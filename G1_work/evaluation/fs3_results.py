"""Summarize FS3 evaluation, rank tuning candidates, and record held-out results."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from statistics import mean

from evaluation.fs3_evaluate import FS0
from training.p4_config import ROOT, put_json

P5 = ROOT / "runs/p5-multi-refine-20261125/checkpoints/iter-002048"
P9 = (
    ROOT / "runs/p9-data-only-20261125/checkpoints/iter-001024",
    ROOT / "runs/p9-uniform-phase-20261125/checkpoints/iter-000512",
)
SEEDS = (42, 43)


def read(path):
    return json.loads(path.read_text())


def report_path(root, suite, seed, model):
    return root / f"{suite}-{seed}" / (model.parent.parent.name + "-" + model.name) / "report.json"


def natural_summary(path, rules):
    rows = read(path)["episodes"]
    absolute = rules["absolute_acceptance_per_suite_per_seed"]
    n = len(rows)
    expected = 20 if rows[0]["split"] == "tuning_validation" else 27
    assert n == expected
    def within_bounds(r):
        return (r["complete"] and
                r["pelvis_mean_m"] <= absolute["mean_pelvis_3d_error_m_max_per_clip"] and
                r["joint_mae_rad"] <= absolute["mean_joint_absolute_error_rad_max_per_clip"])

    complete = sum(r["complete"] for r in rows)
    within = sum(within_bounds(r) for r in rows)
    groups = {}
    for dimension, keys in (
        ("category", lambda r: (r["category"],)),
        ("actor_component", lambda r: ((r["actor_uid"], r["component_id"]),)),
        ("duration_band_s", lambda r: ("20–30" if r["duration_s"] < 30 else "30–60" if r["duration_s"] < 60 else "60+",)),
        ("speed_band", lambda r: (r["speed_band"],)),
        ("transition", lambda r: tuple(r["transitions"] or ("unknown",))),
    ):
        groups[dimension] = {}
        for row in rows:
            for key in keys(row):
                group = groups[dimension].setdefault(str(key), dict(clips=0, natural=0, natural_within_bounds=0))
                group["clips"] += 1
                group["natural"] += row["complete"]
                group["natural_within_bounds"] += within_bounds(row)
    return {
        "report": str(path), "clips": n, "natural": complete, "natural_within_bounds": within,
        "natural_rate": complete / n, "natural_within_bounds_rate": within / n,
        "absolute_pass": complete / n >= absolute["natural_completion_rate_min"]
                         and within / n >= absolute["completion_within_error_bounds_rate_min"],
        "terminations": dict(Counter(t for r in rows for t, flag in r["termination_terms"].items() if flag)),
        "groups": groups,
    }


def episode_trace(path, row):
    with gzip.open(path.parent / row["trace"], "rt") as stream:
        return json.load(stream)["rollout"]


def pairing(base_path, trial_path, seed, rules):
    base, trial = read(base_path), read(trial_path)
    assert base["seed"] == trial["seed"] == seed and base["suite"] == trial["suite"]
    assert base["physical_startup_context"] == trial["physical_startup_context"]
    identity = ("clip_id", "frames", "reference_path", "seed", "ordinary_limit_control_steps")
    pairs, prefix, lost, gained = [], [], [], []
    for x, y in zip(base["episodes"], trial["episodes"], strict=True):
        assert all(x[k] == y[k] for k in identity)
        assert x["component_id"] == y["component_id"]
        if x["complete"] and y["complete"]:
            pairs.append({
                "clip_id": x["clip_id"], "component_id": x["component_id"],
                "horizontal_reduction_m": x["pelvis_horizontal_mean_m"] - y["pelvis_horizontal_mean_m"],
                "joint_mae_increase_rad": y["joint_mae_rad"] - x["joint_mae_rad"],
                "pelvis_3d_reduction_m": x["pelvis_mean_m"] - y["pelvis_mean_m"],
            })
            continue
        if x["complete"] and not y["complete"]:
            lost.append(x["clip_id"])
        if y["complete"] and not x["complete"]:
            gained.append(x["clip_id"])
        a, b = episode_trace(base_path, x), episode_trace(trial_path, y)
        length = min(len(a), len(b))
        assert length == min(x["steps"], y["steps"]) and length
        assert all(u["scored_reference_local_frame"] == v["scored_reference_local_frame"]
                   for u, v in zip(a[:length], b[:length], strict=True))
        prefix.append({
            "clip_id": x["clip_id"], "common_prefix_steps": length,
            "p5_termination": x["termination_terms"], "trial_termination": y["termination_terms"],
            "horizontal_reduction_m": mean(u["pelvis_horizontal_error_m"] - v["pelvis_horizontal_error_m"]
                                           for u, v in zip(a[:length], b[:length], strict=True)),
            "joint_mae_increase_rad": mean(v["joint_mae_rad"] - u["joint_mae_rad"]
                                           for u, v in zip(a[:length], b[:length], strict=True)),
        })
    comp = len({p["component_id"] for p in pairs})
    horizontal = mean(p["horizontal_reduction_m"] for p in pairs) if pairs else None
    joint = mean(p["joint_mae_increase_rad"] for p in pairs) if pairs else None
    target = rules["nominal_mean_horizontal_error_reduction_m_min" if seed == 42 else
                   "startup_variation_mean_horizontal_error_reduction_m_min"]
    checks = {
        "completion_loss": len(lost) <= rules["required_completion_loss_max_per_seed"],
        "both_completed": len(pairs) >= rules["min_both_naturally_completed_pairs_per_seed"],
        "distinct_components": comp >= rules["min_distinct_components_among_pairs_per_seed"],
        "horizontal_error": horizontal is not None and horizontal >= target,
        "joint_error": joint is not None and joint <= rules["mean_joint_mae_increase_rad_max_per_seed"],
    }
    return {
        "checks": checks, "paired_pass": all(checks.values()), "both_complete": len(pairs),
        "distinct_components": comp, "mean_horizontal_reduction_m": horizontal,
        "mean_joint_mae_increase_rad": joint, "lost_natural_completion": lost, "gained_natural_completion": gained,
        "complete_pairs": pairs, "other_pairs": prefix,
    }


def historical(old_path, a022_path, protocol):
    old_report, a022_report = read(old_path), read(a022_path)
    rows = old_report["episodes"]
    rule = protocol["p5_regression"]
    p8 = read(ROOT / rule["p8_nominal_reference"])["episodes"]
    previous = {r["clip_id"]: r for r in p8}
    pilot = next(r for r in rows if r["clip_id"] == rule["first_walk"])
    a022, = a022_report["episodes"]
    a = protocol["p9_long_regression"]
    counts = {s: sum(r["complete"] for r in rows if r["split"] == s) for s in ("train", "validation")}
    groups = {}
    for split, categories in rule["p8_category_complete_counts"].items():
        groups[split] = {}
        for category, prior in categories.items():
            work = [r for r in rows if r["split"] == split and r["category"] == category]
            passed = sum(r["complete"] for r in work)
            groups[split][category] = {
                "complete": passed, "p8_complete": prior, "change": passed - prior,
                "new_failures": [r["clip_id"] for r in work if not r["complete"] and previous[r["clip_id"]]["complete"]],
                "pelvis_3d_mean_delta_m": mean(r["pelvis_mean_m"] - previous[r["clip_id"]]["pelvis_mean_m"] for r in work),
                "joint_mae_delta_rad": mean(r["joint_mae_rad"] - previous[r["clip_id"]]["joint_mae_rad"] for r in work),
            }
    return {
        "old_report": str(old_path), "a022_report": str(a022_path), "old_completed": counts,
        "a084": pilot, "a022": a022, "p8_category_comparison": groups,
        "old_pass": counts["train"] >= rule["min_train_complete"] and
                    counts["validation"] >= rule["min_validation_complete"] and pilot["complete"] and
                    pilot["pelvis_mean_m"] <= rule["first_walk_pelvis_mean_3d_max_m"] and
                    pilot["joint_mae_rad"] <= rule["first_walk_joint_mae_max_rad"],
        "a022_pass": a022["complete"] and a022["pelvis_mean_m"] <= a["nominal_pelvis_mean_3d_max_m"] and
                     a022["joint_mae_rad"] <= a["nominal_joint_mae_max_rad"],
    }


def button_summary(path):
    rows = read(path)["episodes"]
    fields = (
        "pelvis_still_fraction_on_reference_still_steps", "last_half_second_pelvis_speed_m_s",
        "last_half_second_reference_pelvis_speed_m_s", "wrist_world_mean_error_m", "wrist_pelvis_mean_error_m",
        "wrist_final_error_pelvis_m", "actual_excursion_at_reference_peak_m", "reference_peak_excursion_m",
        "actual_recovery_from_peak_m", "reference_recovery_from_peak_m",
    )
    groups = {}
    for key in sorted({r["group"] for r in rows}):
        group = [r for r in rows if r["group"] == key]
        grouped_metrics = {}
        for field in fields:
            values = [r[field] for r in group if r[field] is not None]
            grouped_metrics[field] = {"mean": mean(values) if values else None, "episodes": len(values)}
        groups[key] = {
            "episodes": len(group), "natural": sum(r["complete"] for r in group),
            "reference_peak_reached": sum(r["reference_peak_reached"] for r in group),
            "metrics": grouped_metrics,
        }
    return {"report": str(path), "episodes": len(rows), "groups": groups}


def select(run):
    config = read(FS0)
    natural = config["new_natural_long_walk"]
    training = run / "formal"
    final = max((training / "checkpoints").glob("iter-*"))
    early, later = (run / "eval-validation" / phase for phase in ("early", "later"))
    fs3 = (training / "checkpoints/iter-002048", training / "checkpoints/iter-008192", final)
    candidates = {}
    for model in (P5, *P9, *fs3):
        root = early if model in (P5, *P9, fs3[0]) else later
        results = {}
        for seed in SEEDS:
            base = report_path(early, "tuning", seed, P5)
            path = report_path(root, "tuning", seed, model)
            results[str(seed)] = {
                "natural": natural_summary(path, natural),
                "paired": pairing(base, path, seed, natural["paired_p5_acceptance"]) if model != P5 else None,
                "historical": historical(report_path(root, "old", seed, model),
                                         report_path(root, "a022", seed, model), config),
                "buttons": button_summary(report_path(root, "tuning-buttons", seed, model)),
            }
        candidates[str(model)] = results

    def rank(path):
        r = candidates[str(path)].values()
        absolute_and_pair = sum(s["natural"]["absolute_pass"] and s["paired"]["paired_pass"] for s in r)
        within = [s["natural"]["natural_within_bounds_rate"] for s in r]
        complete = [s["natural"]["natural_rate"] for s in r]
        return (absolute_and_pair, min(within), sum(within), min(complete), sum(complete))

    selected = max(fs3, key=rank)
    put_json(run / "selection.json", {
        "suite": "tuning_validation", "protocol": str(FS0), "selected": str(selected),
        "ranking": "number of seeds passing absolute and paired checks, worst seed within-bounds rate, sum of within-bounds rates, worst seed natural completion rate, sum of natural completion rates, earlier snapshot on tie",
        "fs3_ranks": {str(p): rank(p) for p in fs3}, "candidates": candidates,
    })


def acceptance(run):
    config = read(FS0)
    natural = config["new_natural_long_walk"]
    selection = read(run / "selection.json")
    selected = Path(selection["selected"])
    test_root, exact = run / "eval-test", run / "eval-exact"
    validation = selection["candidates"][str(selected)]
    reload = read(run / "selected-reload/reload.json")
    assert reload["checkpoint"] == str(selected) and reload["process_id"] != reload["saved_pid"]
    test, legacy = {}, {}
    for seed in SEEDS:
        base, trial = [report_path(test_root, "test", seed, p) for p in (P5, selected)]
        test[str(seed)] = {
            "p5": natural_summary(base, natural), "natural": natural_summary(trial, natural),
            "paired": pairing(base, trial, seed, natural["paired_p5_acceptance"]),
            "buttons": button_summary(report_path(test_root, "test-buttons", seed, selected)),
            "p5_buttons": button_summary(report_path(test_root, "test-buttons", seed, P5)),
        }
        different = Path(validation[str(seed)]["historical"]["a022_report"])
        legacy[str(seed)] = historical(report_path(exact, "old", seed, selected), different, config)
    exposure = read(run / "formal/exposure-report.json")
    stats = read(run / "formal/summary.json")
    checks = {
        "full_exposure": exposure["covered"] == exposure["clips"] == 53553 and exposure["agrees_with_online_counts"],
        "all_optimizers_updated": all(stats["optimizer_steps"][key] > 0 for key in ("wm", "actor", "critic")),
        "independent_reload": True,
        "old_nominal": legacy["42"]["old_pass"], "a022_nominal": legacy["42"]["a022_pass"],
    }
    for split, data in (("tuning", validation), ("test", test)):
        for seed in SEEDS:
            row = data[str(seed)]
            checks[f"{split}_{seed}_absolute"] = row["natural"]["absolute_pass"]
            checks[f"{split}_{seed}_paired"] = row["paired"]["paired_pass"]
    put_json(run / "acceptance.json", {
        "status": "FS3 通过" if all(checks.values()) else "FS3 部分完成",
        "checks": checks, "selected": str(selected), "independent_test": test, "legacy_exact": legacy,
        "reload": reload, "exposure_report": str(run / "formal/exposure-report.json"),
        "selected_exposure": read(run / "formal/exposure-at-checkpoints.json")[selected.name],
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("select", "acceptance"))
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    (select if args.mode == "select" else acceptance)(args.run.resolve())
