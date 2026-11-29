"""Record the measured FS3 budget and prepare the formal training directory."""

import argparse
import json
from pathlib import Path

from training.fs3_data import PREPARED, copy_configuration
from training.p4_config import put_json

GIB = 2**30


def prepare(run):
    pair = {}
    for label in ("p9-paired", "v3-paired-repeat"):
        output = run / label
        summary = json.loads((output / "summary.json").read_text())
        exposure = json.loads((output / "exposure-report.json").read_text())
        resources = json.loads((run / "measurements" / (label + ".json")).read_text())
        assert resources["exit_code"] == 0 and exposure["agrees_with_online_counts"]
        assert summary["env_transitions"] == 32768
        assert summary["optimizer_steps"] == {"wm": 57, "actor": 57, "critic": 1140}
        pair[label] = {
            "physical_transitions": summary["env_transitions"],
            "optimizer_steps": summary["optimizer_steps"],
            "core_updates_per_s": summary["steady_updates_per_s_including_collection"],
            "core_physical_transitions_per_s": summary["steady_collect_transitions_per_s"],
            "observed_loop_wall_s": summary["loop_wall_s"],
            "wall_s_with_startup": resources["elapsed_s"],
            "covered": exposure["covered"], "references": exposure["clips"],
            "minimum_resource_gib": {key: value / GIB for key, value in resources["minimum"].items()},
            "peak_process_rss_gib": resources["peak_process_rss_bytes"] / GIB,
            "peak_process_gpu_gib": resources["peak_gpu_process_sampled_bytes"] / GIB,
        }
    settings = {
        "seed": 42, "minimum_iterations": 16384,
        "supplement_after_iterations": 8192, "supplement_reference_steps": 96,
    }
    cap = 32768
    rate = min(row["core_updates_per_s"] for row in pair.values())
    warm_v3 = pair["v3-paired-repeat"]
    startup_s = warm_v3["wall_s_with_startup"] - warm_v3["observed_loop_wall_s"]
    save_interval = 2048
    reserve_gib = {"gpu_free": 4, "host_available": 12, "disk_free": 40}
    assert all(pair["v3-paired-repeat"]["minimum_resource_gib"][key + "_bytes"] > value
               for key, value in reserve_gib.items())
    target = run / "data" / "formal"
    copy_configuration(PREPARED, target)
    config = json.loads((target / "config.json").read_text())
    envs = config["profiles"]["multi"]["num_envs"]
    config["profiles"]["multi"].update(
        max_iterations=cap, save_interval=save_interval, log_interval=128,
    )
    config["fs3_collection"] = {"batch_iterations": 64, "schedule": settings}
    put_json(target / "config.json", config)
    put_json(run / "budget.json", {
        "paired_training": pair, "seed": 42,
        "minimum_iterations": settings["minimum_iterations"], "maximum_iterations": cap,
        "minimum_physical_transitions": settings["minimum_iterations"] * envs,
        "maximum_physical_transitions": cap * envs,
        "expected_optimizer_counts_at_minimum": {"wm": settings["minimum_iterations"] - 7,
                                                "actor": settings["minimum_iterations"] - 7,
                                                "critic": 20 * (settings["minimum_iterations"] - 7)},
        "expected_optimizer_counts_at_cap": {"wm": cap - 7, "actor": cap - 7, "critic": 20 * (cap - 7)},
        "estimated_core_s": [settings["minimum_iterations"] / rate, cap / rate],
        "measured_initialization_s": startup_s,
        "save_interval_iterations": save_interval,
        "evaluation_checkpoints": ["iter-002048", "iter-008192", "last completed snapshot"],
        "reserves_gib": reserve_gib,
        "stop": "all 53,553 clips observed and minimum physical budget reached, or maximum iterations",
        "schedule": settings,
        "supplement": "after iteration 8191, assign pending clips at their final 96 frames on natural resets; requeue any still missing",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    prepare(parser.parse_args().run.resolve())
