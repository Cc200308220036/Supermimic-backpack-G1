"""Compare the full-frame run against already measured motion-only policies."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import mean

import numpy as np

from evaluation.fs3_results import (
    FS0, P5, SEEDS, historical, natural_summary, pairing, read, report_path,
)
from training.p4_config import ROOT, put_json

PREVIOUS = ROOT / "runs/bones-full-20261126-fs3-v1"
PRIOR_CANDIDATE = PREVIOUS / "formal/checkpoints/iter-008192"


def ankle_metrics(report, row=None):
    if row is None:
        row, = read(report)["episodes"]
    with gzip.open(report.parent / row["trace"], "rt") as stream:
        episode = json.load(stream)
    traces = episode["rollout"]
    tracked = episode["metrics"]["tracked_bodies"]
    ankles = {
        side: {"mean_position_error_in_pelvis_frame_m": tracked[side + "_ankle_roll_link"]["position_m"]["mean"]}
        for side in ("left", "right")
    }
    if len(traces) < 54:
        return {"report": str(report), "evaluated_control_steps": 0, "ankles": ankles}
    with np.load(row["reference_path"], allow_pickle=False) as source:
        frame = np.asarray([r["scored_reference_local_frame"] for r in traces])
        stop = len(frame) - int(len(frame) > 1 and frame[-1] == frame[-2])
        selected = slice(25, stop - 25)
        frame = frame[selected]
        assert np.all(np.diff(frame) == 1)
        joints = [source["joint_names"].tolist().index(side + "_ankle_pitch_joint")
                  for side in ("left", "right")]
        target = source["joint_pos"][frame][:, joints].astype(np.float64)
        step = 1 / float(source["fps"])
    actual = np.asarray([r["after_qpos"][7:] for r in traces[selected]])[:, joints]
    pitch_accel = np.abs(np.diff(actual, n=2, axis=0) / step**2)
    ref_accel = np.abs(np.diff(target, n=2, axis=0) / step**2)
    contacts = np.asarray([[side in r["foot_ground_contact_sides"] for side in ("left", "right")]
                           for r in traces[selected]])
    measured = np.quantile(pitch_accel, .95, axis=0)
    reference = np.quantile(ref_accel, .95, axis=0)
    for j, side in enumerate(("left", "right")):
        landing = np.r_[False, ~contacts[:-1, j] & contacts[1:, j]]
        nearby = np.convolve(landing, np.ones(5, dtype=int), mode="same")[1:-1] > 0
        high = pitch_accel[:, j] >= measured[j]
        ankles[side].update({
            "pitch_acceleration_p95_rad_s2": measured[j],
            "reference_pitch_acceleration_p95_rad_s2": reference[j],
            "pitch_acceleration_p95_ratio": measured[j] / reference[j],
            "share_of_top_acceleration_near_touchdown": float(nearby[high].mean()),
            "touchdowns": int(landing.sum()),
        })
    return {"report": str(report), "evaluated_control_steps": len(frame), "ankles": ankles}


def previous_report(model, suite, seed):
    if model == P5:
        base = PREVIOUS / "eval-validation/early"
    elif suite == "old":
        base = PREVIOUS / "eval-exact"
    else:
        base = PREVIOUS / "eval-validation/later"
    return report_path(base, suite, seed, model)


def summarize_model(run, model, protocol):
    config = protocol["new_natural_long_walk"]
    results = {}
    for seed in SEEDS:
        def locate(suite):
            if model in {P5, PRIOR_CANDIDATE}:
                return previous_report(model, suite, seed)
            if suite == "a022" and model.name == "iter-008192":
                return report_path(run / "eval-milestone", suite, seed, model)
            return report_path(run / "eval-tuning", suite, seed, model)

        tuning = locate("tuning")
        results[str(seed)] = {
            "historical": historical(locate("old"), locate("a022"), protocol),
            "ankles": ankle_metrics(locate("a022")),
            "tuning": natural_summary(tuning, config),
            "paired_p5": pairing(previous_report(P5, "tuning", seed), tuning, seed,
                                 config["paired_p5_acceptance"]) if model != P5 else None,
        }
    return results


def rank(results):
    history = results["42"]["historical"]
    seeds = results.values()
    ankle_rows = [row for seed in seeds for row in seed["ankles"]["ankles"].values()]
    return (
        int(history["old_pass"]) + int(history["a022_pass"]),
        min(seed["tuning"]["natural_within_bounds"] for seed in seeds),
        min(seed["tuning"]["natural"] for seed in seeds),
        -mean(row["mean_position_error_in_pelvis_frame_m"] for row in ankle_rows),
        -mean(row.get("pitch_acceleration_p95_ratio", 1000.0) for row in ankle_rows),
    )


def select(run):
    checkpoints = run / "formal/checkpoints"
    final = max(checkpoints.glob("iter-*"))
    candidates = tuple(dict.fromkeys((checkpoints / "iter-008192", checkpoints / "iter-024576", final)))
    protocol = read(FS0)
    models = {str(p): summarize_model(run, p, protocol) for p in (P5, PRIOR_CANDIDATE, *candidates)}
    pick = max(candidates, key=lambda p: rank(models[str(p)]))
    put_json(run / "selection.json", {
        "selected": str(pick), "fully_sampled_checkpoint": str(final),
        "candidate_ranks": {str(p): rank(models[str(p)]) for p in candidates},
        "evaluations": models,
    })


def finalize(run):
    protocol = read(FS0)
    config = protocol["new_natural_long_walk"]
    selection = read(run / "selection.json")
    selected, final = (Path(selection[key]) for key in ("selected", "fully_sampled_checkpoint"))
    tests = {}
    for model in dict.fromkeys((selected, final)):
        results = {}
        for seed in SEEDS:
            trial = report_path(run / "eval-test", "test", seed, model)
            base = report_path(PREVIOUS / "eval-test", "test", seed, P5)
            results[str(seed)] = {
                "absolute": natural_summary(trial, config),
                "paired_p5": pairing(base, trial, seed, config["paired_p5_acceptance"]),
            }
        tests[str(model)] = results
    exact = {}
    for seed in SEEDS:
        source = selection["evaluations"][str(selected)][str(seed)]["historical"]["a022_report"]
        exact[str(seed)] = historical(report_path(run / "eval-exact", "old", seed, selected),
                                      Path(source), protocol)
    reload = read(run / "selected-reload/reload.json")
    assert reload["saved_pid"] != reload["process_id"] and reload["checkpoint"] == str(selected)
    exposure = read(run / "formal/exposure-report.json")
    summary = read(run / "formal/summary.json")
    exposure_by_ckpt = read(run / "formal/exposure-at-checkpoints.json")
    put_json(run / "results.json", {
        "selected": str(selected), "final": str(final), "selected_coverage": exposure_by_ckpt[selected.name],
        "full_frame_coverage": exposure["unique_reference_frames"] == exposure["reference_frames"] == 20840345,
        "physical_transitions": summary["env_transitions"], "optimizer_steps": summary["optimizer_steps"],
        "exposure": exposure, "test": tests, "legacy_exact_selected": exact, "reload": reload,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("select", "finalize"))
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    {"select": select, "finalize": finalize}[args.mode](args.run.resolve())
