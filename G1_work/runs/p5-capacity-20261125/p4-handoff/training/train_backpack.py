"""Train SuperMimic on the local backpack G1 task and save P4 evidence."""

import argparse
import json
import os
import re
import sys
from pathlib import Path
from time import perf_counter

from training.p4_config import (
    ROOT, RUNS, configure_process, describe, make_env_cfg, make_runner_cfg,
    model_layout, put_json, resolve_inputs, versions,
)


def train(config, profile, output):
    import torch
    from mjlab.sim import Simulation
    from supermimic.scripts.train_utils import create_env, setup_device

    from training.backpack_task import TASK_ID
    from training.p4_runner import LocalRunner, PhysicalRecorder, GpuSamples

    inputs = resolve_inputs(config, config["profiles"][profile]["clips"])
    source_versions = versions()
    device = setup_device(config["device"])
    if torch.cuda.get_device_capability(device) != (12, 0):
        raise RuntimeError("P4 expects the local RTX 5090")
    args = make_runner_cfg(config, profile, output.name)
    env_cfg = make_env_cfg(config, inputs["clips"], recorder=PhysicalRecorder)
    (output / "motions.txt").write_text("".join(clip["path"] + "\n" for clip in inputs["clips"]))
    torch.cuda.reset_peak_memory_stats(device)
    free, total = torch.cuda.mem_get_info(device)
    metadata = {
        "config": config, "profile": profile, "inputs": inputs, "versions": source_versions,
        "runner": describe(args), "task_id": TASK_ID, "registry_name": None,
        "command": [sys.executable, "-B", "-m", "training.train_backpack", *sys.argv[1:]],
        "cwd": str(ROOT), "gpu_before_init_mib": {"free": free / 2**20, "total": total / 2**20},
    }
    put_json(output / "configuration.json", metadata)
    graph_times = []
    create_graph = Simulation.create_graph

    def measure_graph(sim):
        start = perf_counter()
        create_graph(sim)
        torch.cuda.synchronize(device)
        graph_times.append(perf_counter() - start)

    with GpuSamples(output / "gpu-memory.csv"):
        # Measure Warp compilation/recording within environment construction.
        from unittest.mock import patch
        start = perf_counter()
        with patch.object(Simulation, "create_graph", measure_graph):
            env = create_env(env_cfg, config["profiles"][profile]["num_envs"], device)
        torch.cuda.synchronize(device)
        env_init = perf_counter() - start
        try:
            start = perf_counter()
            runner = LocalRunner(env, args, TASK_ID, registry_name=None, device=device)
            torch.cuda.synchronize(device)
            layout = model_layout(runner)
            assert (
                (layout["physics_dt_s"], layout["policy_dt_s"], layout["decimation"])
                == (0.005, 0.02, 4)
                and (layout["full_state_dim"], layout["sensor_dim"], layout["env_goal_dim"], layout["actor_goal_dim"])
                == (71, 93, 670, 640)
                and len(layout["tracked_bodies"]) == 14 and layout["anchor"] == "pelvis"
                and layout["joint_names"] == inputs["joint_names"]
                and layout["action_clip"] is None and env.clip_actions is None
            ), layout
            ends = [clip["end"] for clip in inputs["clips"]]
            assert runner.motion.motion_ends.tolist() == ends
            metadata.update(
                env=describe(env_cfg), layout=layout, motion_ends=ends,
                initialization={"environment_s": env_init, "warp_graph_recording_s": graph_times,
                                "runner_s": perf_counter() - start},
            )
            put_json(output / "configuration.json", metadata)
            runner.run_local(output, metadata)
        finally:
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("single", "multi"))
    parser.add_argument("run_id")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/train/p4.json")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.run_id):
        parser.error("run_id must be a directory name inside runs")
    config = json.loads(args.config.read_text())
    output = RUNS / args.run_id
    output.mkdir(exist_ok=False)
    with (output / "console.log").open("w") as console:
        os.dup2(console.fileno(), sys.stdout.fileno())
        os.dup2(console.fileno(), sys.stderr.fileno())
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
    configure_process(output)
    # Store local artifacts, including subprocess output, in this run.
    os.chdir(output)
    train(config, args.profile, output)


if __name__ == "__main__":
    main()
