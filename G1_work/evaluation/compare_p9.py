"""Compare matched P9 physical rollouts with their P5 initialization."""

import argparse
import json
from pathlib import Path

from training.p4_config import ROOT, put_json


SUITES = ("long", "added", "regression")


def read(path):
    return json.loads(path.read_text())


def batch_reports(paths):
    return {suite: {(job["checkpoint"], job["seed_override"]): Path(job["report"])
                    for job in read(path) if job["status"] == "complete"}
            for suite, path in zip(SUITES, paths, strict=True)}


def compare_rollouts(base, trial):
    env_a, env_b = (read(path.with_name("environment.json")) for path in (base, trial))
    keys = ("seed", "step_dt_s", "max_episode_steps", "physical_context",
            "payload_kg", "gravity_m_s2", "termination")
    if any(env_a[key] != env_b[key] for key in keys):
        raise ValueError(f"Physical conditions differ: {base} and {trial}")
    if read(base.with_name("inputs.json")) != read(trial.with_name("inputs.json")):
        raise ValueError(f"Ordered physical reference sets differ: {base} and {trial}")
    a, b = read(base), read(trial)
    changes = []
    for old, new in zip(a["episodes"], b["episodes"], strict=True):
        if old["clip_id"] != new["clip_id"]:
            raise ValueError("Episode order differs from the reference run")
        changes.append({
            "clip_id": new["clip_id"], "split": new["split"], "category": new["category"],
            "reference_complete": old["complete"], "complete": new["complete"],
            "reference_seconds": old["seconds"], "seconds": new["seconds"],
            "reference_termination": old["termination"], "termination": new["termination"],
            "pelvis_mean_delta_m": new["pelvis_mean_m"] - old["pelvis_mean_m"],
            "joint_mae_delta_rad": new["joint_mae_rad"] - old["joint_mae_rad"],
        })
    return a, b, {
        "reference_report": str(base), "candidate_report": str(trial),
        "reference_splits": a["splits"], "splits": b["splits"],
        "meets_nominal_thresholds": b["meets_nominal_thresholds"],
        "regressions": [row for row in changes if row["reference_complete"] and not row["complete"]],
        "gains": [row for row in changes if row["complete"] and not row["reference_complete"]],
        "paired_episodes": changes,
    }


def rank(reference, trials, rules):
    initial = str((ROOT / rules["initial_checkpoint"]).resolve(strict=True))
    nominal = rules["nominal_seed"]
    varied = rules["startup_variation_seed"]
    seeds = nominal, varied
    eligible_checkpoints = set.intersection(*({checkpoint for checkpoint, seed in batch if seed == nominal
                                               and (checkpoint, varied) in batch} for batch in trials.values()))
    results = []
    for ckpt in sorted(eligible_checkpoints):
        pairs = {suite: {seed: compare_rollouts(reference[suite][initial, seed], jobs[ckpt, seed])
                         for seed in seeds} for suite, jobs in trials.items()}
        old_long, long, _ = pairs["long"][nominal]
        varied_long = pairs["long"][varied][1]["pilot"]
        old_added, added, _ = pairs["added"][nominal]
        _, regression, _ = pairs["regression"][nominal]
        validation = added["splits"]["validation"]
        legacy = regression["splits"]
        gain = old_long["pilot"]["pelvis_horizontal_mean_m"] - long["pilot"]["pelvis_horizontal_mean_m"]
        joint_increase = long["pilot"]["joint_mae_rad"] - old_long["pilot"]["joint_mae_rad"]
        measures = {
            "legacy_nominal": regression["p5_pass"],
            "long_nominal": long["acceptance_pass"],
            "added_nominal": added["acceptance_pass"] and all(
                value["complete"] >= rules["added_nominal_validation_min_per_category"]
                for value in validation["categories"].values()),
            "improved_coverage_or_drift": validation["complete"] > old_added["splits"]["validation"]["complete"]
            or (gain >= rules["long_nominal_horizontal_gain_m"]
                and joint_increase <= rules["long_nominal_max_joint_error_increase_rad"]),
        }
        iteration = read(Path(ckpt) / "configuration.json")["iteration"]
        sort_values = [all(measures.values()), validation["complete"], varied_long["complete"],
                       -long["pilot"]["pelvis_horizontal_mean_m"], legacy["validation"]["complete"],
                       legacy["train"]["complete"], -iteration]
        results.append({
            "checkpoint": ckpt, "iteration": iteration, "eligible": all(measures.values()), "checks": measures,
            "long_horizontal_gain_m": gain, "long_joint_mae_increase_rad": joint_increase,
            "long_nominal": long["pilot"], "long_startup_variation": varied_long, "rank_values": sort_values,
            "comparisons": {suite: {seed: values[2] for seed, values in reports.items()}
                            for suite, reports in pairs.items()},
        })
    if not results:
        raise ValueError("No candidate has completed all three suites at both seeds")
    return sorted(results, reverse=True, key=lambda row: row["rank_values"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", nargs=3, type=Path, required=True, metavar=SUITES)
    parser.add_argument("--candidate", nargs=3, type=Path, action="append", required=True, metavar=SUITES)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    trials = {suite: {} for suite in SUITES}
    for paths in args.candidate:
        for suite, jobs in batch_reports(paths).items():
            if trials[suite].keys() & jobs.keys():
                raise ValueError(f"Duplicate candidate results for {suite}")
            trials[suite].update(jobs)
    results = rank(batch_reports(args.reference), trials, read(ROOT / "configs/eval/p9_acceptance.json"))
    put_json(args.output, results)
    print(results[0]["checkpoint"], results[0]["checks"])


if __name__ == "__main__":
    main()
