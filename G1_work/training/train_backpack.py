"""Train SuperMimic on the local backpack G1 task."""

import argparse
import json
import os
import re
from shutil import copytree
import sys
from pathlib import Path
from time import perf_counter

from training.p4_config import (
    ROOT, RUNS, configure_process, describe, make_env_cfg, make_runner_cfg,
    model_layout, put_json, resolve_inputs, versions,
)


def train(config, profile, output, *, initial_checkpoint=None, prepared_inputs=None,
          runner_cls=None, checkpoint_reader=None, source_versions=None):
    import torch
    from mjlab.sim import Simulation
    from supermimic.scripts.train_utils import create_env, setup_device

    from training.backpack_task import TASK_ID
    from training.p4_runner import LocalRunner, PhysicalRecorder, GpuSamples

    inputs = prepared_inputs
    if inputs is None:
        inputs = resolve_inputs(config, config["profiles"][profile]["clips"])
    if source_versions is None:
        source_versions = versions()
    args = make_runner_cfg(config, profile, output.name)
    paper = config.get("paper_training", False)
    initial_completed_rounds = 0
    if initial_checkpoint is not None:
        from training.check_checkpoint import read_checkpoint, restore_weights

        previous = (checkpoint_reader or read_checkpoint)(initial_checkpoint)
        if paper:
            initial_completed_rounds = previous.get("completed_rounds")
            if (
                type(initial_completed_rounds) is not int
                or not 0 < initial_completed_rounds < args.max_iterations
                or previous.get("iteration") != initial_completed_rounds - 1
            ):
                raise ValueError("Paper continuation requires a checkpoint saved before the target round")

    device = setup_device(config["device"])
    if paper and config.get("training_precision") == "fp32":
        from mjlab.utils.torch import configure_torch_backends

        configure_torch_backends(allow_tf32=False)
    if torch.cuda.get_device_capability(device) != (12, 0):
        raise RuntimeError("Backpack training expects the local RTX 5090")
    env_cfg = make_env_cfg(config, inputs["clips"], recorder=PhysicalRecorder)
    if "packed_motion" in inputs:
        env_cfg.commands["motion"].motion_file = inputs["packed_motion"]
    (output / "motions.txt").write_text("".join(clip["path"] + "\n" for clip in inputs["clips"]))
    torch.cuda.reset_peak_memory_stats(device)
    free, total = torch.cuda.mem_get_info(device)
    metadata = {
        "config": config, "profile": profile, "inputs": inputs, "versions": source_versions,
        "runner": describe(args), "task_id": TASK_ID, "registry_name": None,
        "command": sys.orig_argv,
        "process_id": os.getpid(), "cwd": str(ROOT),
        "initial_checkpoint": str(initial_checkpoint) if initial_checkpoint else None, "gpu_before_init_mib": {"free": free / 2**20, "total": total / 2**20},
    }
    if paper:
        metadata["initial_completed_rounds"] = initial_completed_rounds
    if "evaluation_protocol" in config:
        protocol = ROOT / config["evaluation_protocol"]
        metadata["evaluation_protocol"] = json.loads(protocol.read_text())
        put_json(output / "evaluation-protocol.json", metadata["evaluation_protocol"])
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
            runner = (runner_cls or LocalRunner)(env, args, TASK_ID, registry_name=None, device=device)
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
            if initial_checkpoint is not None:
                if previous["layout"] != layout or previous["versions"] != source_versions:
                    raise ValueError("Initial weights require the same model layout and dependency versions")
                metadata["initial_fixed_outputs"] = restore_weights(runner, initial_checkpoint, config=previous["config"])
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
    parser.add_argument("--cache-from", help="Reuse compiled kernels from a previous local run")
    parser.add_argument("--initialize-from", type=Path,
                        help="Strictly load model weights and normalization into a new experiment")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.run_id):
        parser.error("run_id must be a directory name inside runs")
    initial_checkpoint = None
    if args.initialize_from is not None:
        initial_checkpoint = args.initialize_from.resolve(strict=True)
        if not initial_checkpoint.is_relative_to(RUNS) or initial_checkpoint.parent.name != "checkpoints":
            parser.error("initial weights must be a local checkpoint")
    config = json.loads(args.config.read_text())
    output = RUNS / args.run_id
    cache_source = None
    if args.cache_from:
        cache_source = (RUNS / args.cache_from).resolve()
        if cache_source.parent != RUNS or not (cache_source / "configuration.json").is_file():
            parser.error("cache source must be a previous local run")
    output.mkdir(exist_ok=False)
    if cache_source is not None:
        for name in ("warp-cache", "inductor-cache", "triton-cache"):
            if (cache_source / name).is_dir():
                copytree(cache_source / name, output / name)
    with (output / "console.log").open("w") as console:
        os.dup2(console.fileno(), sys.stdout.fileno())
        os.dup2(console.fileno(), sys.stderr.fileno())
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
    configure_process(output)
    # Store local artifacts, including subprocess output, in this run.
    os.chdir(output)
    train(config, args.profile, output, initial_checkpoint=initial_checkpoint)


if __name__ == "__main__":
    main()
