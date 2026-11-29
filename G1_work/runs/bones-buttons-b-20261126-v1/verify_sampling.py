"""逐项核对新作业的初始化、配置、回放和实际首帧。"""

import json
from pathlib import Path
import sys

import numpy as np
import torch

from training.p4_config import ROOT, put_json

run = Path(__file__).resolve().parent
job = run / sys.argv[1]


def load(path):
    return json.loads(path.read_text())


def differences(a, b, prefix=""):
    if isinstance(a, dict) and isinstance(b, dict):
        result = []
        for key in a.keys() | b.keys():
            result += differences(a.get(key), b.get(key), (prefix + "." + key).strip("."))
        return sorted(result)
    return [prefix] if a != b else []


meta = load(job / "configuration.json")
previous = load(Path(meta["initial_checkpoint"]) / "configuration.json")
runner = meta["runner"]
env_changes = differences(previous["env"], meta["env"])
runner_changes = differences(previous["runner"], runner)
assert env_changes == ["commands.motion.motion_file"]
assert set(runner_changes) <= {"run_name", "save_interval", "log_interval", "max_iterations"}
assert previous["layout"] == meta["layout"]
init = load(job / "initial-state.json")
assert init["replay_transitions"] == 0 and set(init["optimizer_steps"].values()) == {0}
assert runner["slot_mix"] == {"motion": 1.0, "velocity": 0.0}
assert (runner["wm"]["lr"], runner["policy"]["lr"]) == (2e-4, 5e-5)
layout = meta["layout"]
report = {
    "checkpoint": init["checkpoint"], "environment_configuration_changes": env_changes,
    "training_configuration_changes": runner_changes, "model_and_action_layout_equal": True,
    "physics_step_s": layout["physics_dt_s"], "control_step_s": layout["policy_dt_s"],
    "slot_mix": runner["slot_mix"], "history": runner["history_length"],
    "buffer_size": runner["buffer_size"], "replay_ratio": runner["replay_ratio"],
    "world_model": {key: runner["wm"][key] for key in ("lr", "batch_size", "horizon")},
    "actor_critic": {key: runner["policy"][key] for key in ("lr", "batch_size", "horizon")},
    "initial_state": init,
}
replay = load(job / "replay-sampling.json")
summed = {name: dict.fromkeys(counts, 0) for name, counts in replay.items()}
with (job / "training.jsonl").open() as stream:
    for line in stream:
        for batch in json.loads(line)["learning"]:
            for name, counts in batch["replay_samples"].items():
                assert sum(counts.values()) == 128
                for key, count in counts.items():
                    summed[name][key] += count
assert summed == replay
report["actual_replay_sequences"] = summed
summary = load(job / "summary.json")
report["optimizer_steps"] = summary["optimizer_steps"]
exposure = load(job / "exposure-report.json")
report["observed_pools"] = exposure["pools"]
report["schedule_verification"] = exposure["schedule_verification"]

# 第一批包含两个环境实际存入回放的首个状态，可直接与源动作比较。
batch = next(iter(sorted((job / "physical-batches").glob("*.pt"))))
first = torch.load(batch, map_location="cpu", weights_only=True)["samples"][0]
assert first["iteration"] == 0
clips = meta["inputs"]["clips"]
ends = np.array([clip["end"] for clip in clips])
rows = []
for env in (0, 1):
    slot, = (first["env"] == env).nonzero().flatten().tolist()
    motion_time = int(first["before"]["motion_time"][slot])
    clip = clips[np.searchsorted(ends, motion_time, side="right")]
    assert clip["start"] == motion_time
    with np.load(ROOT / clip["path"], allow_pickle=False) as data:
        ref = np.r_[data["root_pos_w"][0], data["root_quat_w"][0], data["joint_pos"][0]]
    state = first["before"]["state"][slot, :36].numpy()
    err = np.abs(state - ref)
    rows.append({"environment": env, "clip_id": clip["clip_id"], "local_frame": 0,
                 "root_position_max_abs_m": float(max(err[:3])),
                 "root_quaternion_max_abs": float(max(err[3:7])),
                 "joint_position_max_abs_rad": float(max(err[7:]))})
    assert max(err[:3]) < 1e-5 and max(err[3:7]) < 1e-5
report["first_replay_states"] = rows
console = (run / "measurements" / ("train-" + job.name + ".console.log")).read_text()
report["line_search_iteration_messages"] = console.count("linesearch iterations limit reached")
put_json(job / "sampling-verification.json", report)
