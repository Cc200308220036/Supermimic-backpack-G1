"""Summarize measured capacity, exposure and the budget for a full load."""

import argparse
import csv
from pathlib import Path
from time import monotonic

import numpy as np

from data_tools.fs2_motions import RELEASE, ordered_inputs, read_json, records
from data_tools.fs1_screen import WIDTHS
from training.fs2_measure import GIB, RESERVES, resources
from training.p4_config import ROOT, put_json

TIERS = (("p9", "p9-measured", "p9"), ("1000", "1000", "train-1000"),
         ("10000", "10000", "train-10000"), ("full", "full", "train-full"))


def measured(root, phase):
    directory = root / "measurements"
    value = read_json(directory / f"{phase}.json")
    rows = [row for row in records(directory / f"{phase}.resources.jsonl") if row["pid"] == value["pid"]]
    assert value["exit_code"] == 0 and value["failure"] is None
    return value | {"peak_family_rss_bytes": max(row["family_rss_bytes"] for row in rows)}


def verify_exposure(output, clips, summary):
    import torch

    trace = torch.load(output / "physical-transitions.pt", weights_only=True, map_location="cpu")
    ends = np.array([clip["end"] for clip in clips], dtype=np.int64)
    starts = np.r_[0, ends[:-1]]
    frames = trace["pre_step_reference_by_iteration_and_env"].numpy().flatten()
    assert len(frames) == summary["env_transitions"]
    assert np.all((frames >= 0) & (frames < ends[-1]))
    clip_index = np.searchsorted(ends, frames, side="right")
    counts = np.bincount(clip_index, minlength=len(ends))
    assert counts.tolist() == [summary["clip_transitions"][clip["clip_id"]] for clip in clips]
    frame_in_clip = frames - starts[clip_index]
    thirds = 3 * frame_in_clip // (ends - starts)[clip_index]
    third_counts = np.bincount(3 * clip_index + thirds, minlength=3 * len(ends)).reshape(-1, 3)
    low = np.full(len(ends), -1)
    low[counts > 0] = ends[-1]
    high = np.full(len(ends), -1)
    np.minimum.at(low, clip_index, frame_in_clip)
    np.maximum.at(high, clip_index, frame_in_clip)
    terms = {key: np.zeros(len(ends), dtype=np.int64) for key in summary["termination_terms"]}
    any_terms = np.zeros(len(ends), dtype=np.int64)
    for row in trace["samples"]:
        all_flags = row["termination_terms"]
        row_clips = np.searchsorted(ends, row["before"]["motion_time"].numpy(), side="right")
        for name, flags in all_flags.items():
            np.add.at(terms[name], row_clips[flags.numpy()], 1)
        done = np.logical_or.reduce([f.numpy() for f in all_flags.values()])
        np.add.at(any_terms, row_clips[done], 1)
        assert np.array_equal((row["before"]["terminated"] | row["before"]["truncated"]).numpy(), done)
        valid = row["before"]["motion_time"].numpy() == ends[row_clips] - 1
        assert np.array_equal(all_flags["motion_end"].numpy(), valid)

    assert {k: int(v.sum()) for k, v in terms.items()} == summary["termination_terms"]
    with (output / "exposure.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["index", "source_index", "clip_id", "frames", "transitions", "earliest_local_frame",
                         "latest_local_frame", "first_third", "middle_third", "last_third", "any_end", *terms])
        for idx, clip in enumerate(clips):
            writer.writerow([idx, clip["source_index"], clip["clip_id"], clip["frames"], counts[idx],
                             low[idx], high[idx], *third_counts[idx], any_terms[idx],
                             *(value[idx] for value in terms.values())])
    return {
        "clips_exposed": int(np.count_nonzero(counts)), "zero_exposure": int(np.count_nonzero(counts == 0)),
        "physical_episode_ends": int(any_terms.sum()), "sampled_local_thirds": third_counts.sum(0).tolist(),
        "terminations": summary["termination_terms"],
    }


def tier_report(root, index, location, phase):
    output = root / location
    data = root / "data" / index
    summary = read_json(output / "summary.json")
    config = read_json(output / "configuration.json")
    stages = list(records(output / "training.jsonl"))
    train_measure = measured(root, phase)
    pack = read_json(data / "pack.json")
    p9 = read_json(ROOT / "runs/p9-data-only-20261125/configuration.json")
    env = config["env"]
    assert {key for key in env if env[key] != p9["env"][key]} == {"commands", "episode_length_s"}
    motion = env["commands"]["motion"]
    assert {key for key in motion if motion[key] != p9["env"]["commands"]["motion"][key]} == {"motion_file"}
    assert {key for key, value in config["runner"].items() if value != p9["runner"][key]} == {
        "run_name", "log_interval", "save_interval", "max_iterations"}
    assert len(stages) == 64 and summary["env_transitions"] == 32768
    assert summary["optimizer_steps"] == {"wm": 57, "actor": 57, "critic": 1140}
    assert summary["updates"] == 57 and summary["steady_iterations"] >= 32
    all_updates = [event for stage in stages for event in stage["learning"]]
    assert len(all_updates) == 57 and all(u["wm_graph"] and u["policy_graph"] for u in all_updates[4:])
    grad_metrics = {key: {measure: min(u[key][measure] for u in all_updates)
                          for measure in ("grad_l2", "max_parameter_delta")}
                    for key in ("wm", "actor", "critic")}
    assert all(np.isfinite(x) and x > 0 for module in grad_metrics.values() for x in module.values())
    compiler = read_json(output / "torch-compiler-times.json")
    prewarm = [stage for stage in stages if not stage["learning"] or stage["learning"][0]["update"] <= 4]
    first = all_updates[0]
    console = (root / "measurements" / f"{phase}.console.log").read_text()
    pack_phase = f"pack-{index}"
    if index == "full" and (root / "measurements/pack-full-sequential.json").is_file():
        pack_phase = "pack-full-sequential"
    pack_measured = (root / "measurements" / f"{pack_phase}.json").is_file()
    return {
        "clips": pack["clips"], "frames": pack["frames"], "limits_s": config["config"]["episode_length_s"],
        "budget": config["config"]["profiles"]["multi"], "data_pack": pack,
        "physical_settings_and_models_match_p9": True,
        "pack_resources": measured(root, pack_phase) if pack_measured else None,
        "input_check_s": read_json(output / "input-check.json")["elapsed_s"],
        "loader": read_json(output / "loader.json"),
        "initialization": config["initialization"], "initial_fixed_outputs": config["initial_fixed_outputs"],
        "compilation_and_warmup": {
            "torch_inner_compile_events_s": compiler["_compile.compile_inner"],
            "first_collect_s": stages[0]["collect_s"], "first_wm_update_s": first["wm_s"],
            "first_policy_update_s": first["policy_s"], "warmup_collection_s": sum(s["collect_s"] for s in prewarm),
            "warmup_learning_s_with_first_updates": sum(u["wm_s"] + u["policy_s"]
                                                        for s in prewarm for u in s["learning"]),
            "warmup_rounds": len(prewarm), "warmup_updates": 4, "steady_updates": 53,
            "first_wm_graph_update": next(u["update"] for u in all_updates if u["wm_graph"]),
            "first_policy_graph_update": next(u["update"] for u in all_updates if u["policy_graph"]),
        },
        "train_resources": train_measure,
        "training": {key: value for key, value in summary.items() if key != "clip_transitions"},
        "optimizer_metric_minima": grad_metrics, "exposure": verify_exposure(output, ordered_inputs(data), summary),
        "warnings": {"solver_iterations_limit_lines": console.count("solver iterations limit reached"),
                     "linesearch_iterations_limit_lines": console.count("linesearch iterations limit reached")},
    }


def verify_release_order(root):
    release = list(records(RELEASE / "release/train.jsonl"))
    indices = {}
    for name, count in (("1000", 1000), ("10000", 10000), ("full", 53545)):
        clips = ordered_inputs(root / "data" / name)
        original = [clip["source_index"] for clip in clips]
        assert len(clips) == count and sorted(set(original)) == original
        for clip in clips:
            row = release[clip["source_index"]]
            assert (clip["clip_id"], clip["path"], clip["frames"]) == (
                row["stable_id"], row["output_path"], row["output_frames"])
        indices[name] = original
    assert set(indices["1000"]) <= set(indices["10000"])
    assert indices["full"] == list(range(len(release)))
    put_json(root / "ordered-release-verification.json", {
        "release": str(RELEASE / "release/train.jsonl"),
        "ordered_counts": {name: len(original) for name, original in indices.items()},
        "frames": sum(row["output_frames"] for row in release),
        "all_ids_paths_frames_and_order_match": True, "nested_sample_membership_verified": True,
    })


def project_full(root):
    medium = read_json(root / "data/10000/pack.json")
    metric = measured(root, "train-10000")
    summary = read_json(root / "10000/summary.json")
    target = read_json(root / "data/full/coverage.json")
    current = resources(root, 0, monotonic())
    width = sum(WIDTHS.values())
    target_bytes = width * 4 * target["frames"]
    change = target_bytes - medium["array_bytes"]
    observed_gpu = int(summary["gpu_sampled_process_peak_mib"] * 2**20)
    # Allow two copies of the increase and 1 GiB for changing allocations and the compiler.
    gpu_expected = observed_gpu + 2 * change + GIB
    host_margin = 2 * change + GIB
    disk_margin = target_bytes + 2 * GIB
    predicted = {
        "gpu_free_bytes": current["gpu_free_bytes"] - gpu_expected,
        "host_available_bytes": min(current["host_available_bytes"], metric["minimum"]["host_available_bytes"]) - host_margin,
        "disk_free_bytes": current["disk_free_bytes"] - disk_margin,
    }
    fits = all(predicted[key] >= value for key, value in RESERVES.items())
    put_json(root / "full-preflight.json", {
        "medium_clips": medium["clips"], "medium_frames": medium["frames"], "medium_gpu_peak_bytes": observed_gpu,
        "medium_min_host_available_bytes": metric["minimum"]["host_available_bytes"],
        "target_clips": target["clips"], "target_frames": target["frames"],
        "target_array_bytes": target_bytes, "array_increase_bytes": change,
        "gpu_expected_process_budget_bytes": gpu_expected, "host_additional_budget_bytes": host_margin,
        "disk_additional_budget_bytes": disk_margin, "current": current,
        "predicted_free_bytes": predicted, "reserves": RESERVES, "try_full_load": fits,
    })
    if not fits:
        raise SystemExit("Current resource estimate does not meet the full-load reserves")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("tiers", "project-full"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if args.mode == "project-full":
        project_full(root)
    else:
        verify_release_order(root)
        put_json(root / "capacity-report.json", {
            index: tier_report(root, index, location, phase)
            for index, location, phase in TIERS
            if (root / location / "summary.json").is_file() and (root / "measurements" / f"{phase}.json").is_file()
        })


if __name__ == "__main__":
    main()
