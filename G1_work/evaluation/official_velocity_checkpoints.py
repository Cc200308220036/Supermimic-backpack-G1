"""用统一的 MuJoCo 条件评测背包 G1 速度接续保存点。"""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import torch

from deploy.play_official_comparison import refresh_state, use_official_sources


COMMAND_RANGES = ((-1.5, 2.0), (-1.32, 1.32), (-3.35, 3.35))
HEADINGS = (0, 90, 180, 270)
STEP_TEST_STEPS = 250
MEASUREMENT_STEPS = 100


def command_grid():
    axes = [
        np.concatenate((np.linspace(lo, 0, 8), np.linspace(0, hi, 8)[1:]))
        for lo, hi in COMMAND_RANGES
    ]
    result = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        for first in axes[i]:
            for second in axes[j]:
                if first != 0 or second != 0:
                    goal = [0.0, 0.0, 0.0]
                    goal[i], goal[j] = first, second
                    result.append(goal)
    return np.asarray(result, dtype=np.float32)


def evaluation_config(stance):
    from training.p4_config import make_env_cfg

    config = {
        "robot_xml": "../g1_backpack_mjlab/xmls/g1.xml",
        "seed": 42,
        "mujoco_solver": {"iterations": 30, "ls_iterations": 50},
        "motion_sampling_mode": "start",
    }
    return make_env_cfg(config, [{"path": str(stance)}])


class SpeedSimulation:
    def __init__(self, stance, commands, headings, device, *, foot_contacts=False):
        from evaluation.fs3_rollout import (
            paper_startup_conditions,
            set_startup_conditions,
        )
        from mjlab.utils.lab_api.math import quat_mul
        from supermimic.scripts.train_utils import create_env

        cfg = evaluation_config(stance)
        cfg.commands.clear()
        cfg.rewards.clear()
        cfg.terminations.clear()
        cfg.observations = {key: cfg.observations[key] for key in ("full_state", "actor")}
        cfg.auto_reset = False
        if foot_contacts:
            from mjlab.sensor import ContactMatch, ContactSensorCfg

            cfg.scene.sensors += (
                ContactSensorCfg(
                    name="evaluation_feet",
                    primary=ContactMatch(
                        "subtree",
                        r"^(left_ankle_roll_link|right_ankle_roll_link)$",
                        "robot",
                    ),
                    secondary=ContactMatch("body", "terrain"),
                    fields=("force",),
                    reduce="netforce",
                ),
            )
        self.env = create_env(cfg, len(commands), device)
        self.raw = self.env.unwrapped
        set_startup_conditions(self.raw, paper_startup_conditions(self.raw))
        self.goal = torch.as_tensor(commands, dtype=torch.float32, device=device)

        with np.load(stance, allow_pickle=False) as data:

            def live(x):
                return torch.tensor(x, dtype=torch.float32, device=device)

            self.root = live(
                np.r_[data["root_pos_w"][0], data["root_quat_w"][0], np.zeros(6)]
            )
            self.joints = (
                live(data["joint_pos"][0]).expand(len(commands), -1).contiguous()
            )
        angle = torch.as_tensor(headings, device=device, dtype=torch.float32) * (
            math.pi / 360.0
        )
        rotation = torch.zeros(len(commands), 4, device=device)
        rotation[:, 0], rotation[:, 3] = torch.cos(angle), torch.sin(angle)
        self.root = self.root.expand(len(commands), -1).clone()
        self.root[:, :3] += self.raw.scene.env_origins
        self.root[:, 3:7] = quat_mul(rotation, self.root[:, 3:7])
        self.joint_velocity = torch.zeros_like(self.joints)

    def reset(self):
        self.env.reset()
        robot = self.raw.scene["robot"]
        robot.write_root_state_to_sim(self.root)
        robot.write_joint_state_to_sim(self.joints, self.joint_velocity)
        robot.reset()
        obs = refresh_state(self.raw)
        self.sensor = obs["actor"]
        self.history = None
        return obs["full_state"]

    def advance(self, actor, representation, state, survived):
        from supermimic.tasks.task_spec import build_actor_obs_td

        if actor.history_length == 1:
            sensor = representation.represent(state).unsqueeze(1)
        else:
            frame = self.sensor.unsqueeze(1)
            if self.history is None:
                self.history = frame.repeat(1, actor.history_length, 1)
            else:
                self.history = torch.cat((self.history[:, 1:], frame), dim=1)
            sensor = self.history
        action = actor(build_actor_obs_td({"velocity": self.goal}, sensor))
        obs, _, _, _ = self.env.step(torch.where(survived[:, None], action, 0.0))
        self.sensor = obs["actor"]
        state = obs["full_state"]
        tilt = 2 * state[:, 4:6].square().sum(-1)
        survived &= (
            (state[:, 2] >= 0.35) & (tilt <= 0.7) & torch.isfinite(state).all(dim=-1)
        )
        return torch.nan_to_num(state)

    def measured_velocity(self, state):
        from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

        start = 7 + self.env.num_actions
        planar = quat_apply_inverse(
            yaw_quat(state[:, 3:7]), state[:, start : start + 3]
        )[:, :2]
        return torch.cat((planar, state[:, start + 5 : start + 6]), dim=-1)

    @torch.inference_mode()
    def step_test(self, actor, representation, commands):
        state = self.reset()
        survived = torch.ones(len(self.goal), dtype=torch.bool, device=self.goal.device)
        velocities = torch.zeros_like(self.goal)
        for t in range(STEP_TEST_STEPS):
            state = self.advance(actor, representation, state, survived)
            if t >= STEP_TEST_STEPS - MEASUREMENT_STEPS:
                velocities += self.measured_velocity(state)
        average = velocities / MEASUREMENT_STEPS
        relative = (average - self.goal).norm(dim=-1) / self.goal.norm(dim=-1)
        errors = relative.cpu().numpy().reshape(len(HEADINGS), len(commands)).T
        success = survived.cpu().numpy().reshape(len(HEADINGS), len(commands)).T
        medians = [
            float(np.median(e[ok])) if ok.any() else None
            for e, ok in zip(errors, success, strict=True)
        ]
        finite = [error for error in medians if error is not None]
        return {
            "all_trials_fell_commands": int((~success.any(axis=1)).sum()),
            "fell_trials": int((~success).sum()),
            "total_trials": int(success.size),
            "median_relative_error": float(np.median(finite)) if finite else None,
            "p90_relative_error": float(np.quantile(finite, 0.90)) if finite else None,
            "commands": [
                {"failed_trials": int((~ok).sum()), "median_relative_error": median}
                for ok, median in zip(success, medians, strict=True)
            ],
        }


def load_actor(file):
    return torch.load(file, map_location="cpu", weights_only=True)


def rank_key(item):
    error = item["median_relative_error"]
    return (
        item["all_trials_fell_commands"],
        item["fell_trials"],
        math.inf if error is None else error,
        item["continuation_steps"],
    )


def write_report(output, report):
    pending = output.with_suffix(".pending")
    pending.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    pending.replace(output)


def evaluation_actor(stance, initial, device):
    from supermimic.runners.run_config import load_runner_cfg
    from supermimic.runners.supermimic_runner import (
        SuperMimicRunnerCfg,
        build_actor,
        build_world_model,
    )
    from supermimic.scripts.train_utils import create_env

    source = initial / "metadata.json"
    if source.is_file():
        metadata = json.loads(source.read_text())
        cfg = load_runner_cfg({"runner_cfg": metadata["runner"]})
        cfg.velocity_history_encoder |= cfg.velocity_distillation
        initial_step = metadata["initial_step"] + (
            metadata["training_steps"] if "training_steps" in metadata else metadata["continuation_steps"]
        )
        packed = initial.parents[4] / "packed"
    else:
        cfg = SuperMimicRunnerCfg()
        initial_step = 140000
        packed = initial.parents[1] / "data/packed"
    cfg.slot_mix = {"motion": 0.0, "velocity": 1.0}
    joint_names = json.loads((packed / "joint_names.json").read_text())
    with TemporaryDirectory(prefix="g1-velocity-stance-") as directory:
        motion_file = Path(directory) / "standing.npz"
        with np.load(stance, allow_pickle=False) as pose:
            np.savez(motion_file, **dict(pose), joint_names=joint_names, fps=50)
        construction = create_env(evaluation_config(motion_file), 1, device)
        try:
            wm = build_world_model(cfg, construction, device)
            actor = build_actor(cfg, wm, device).eval()
            representation = wm.representation
        finally:
            construction.close()
    return actor, representation, initial_step


def evaluate(checkpoints, initial, stance, output):
    from supermimic.scripts.train_utils import setup_device

    device = setup_device("cuda:0")
    torch.set_num_threads(1)
    checkpoints = sorted(checkpoints.glob("step-*"))
    expected = list(range(5000, 100_001, 5000))
    if [int(p.name.removeprefix("step-")) for p in checkpoints] != expected:
        raise ValueError("需要 5,000 至 100,000 轮的 20 个保存点")
    actor, representation, initial_step = evaluation_actor(stance, initial, device)
    reference = load_actor(initial / "actor.pt") if actor.history_length == 1 else None
    commands = command_grid()
    assert commands.shape == (672, 3)
    sim = SpeedSimulation(
        stance,
        np.tile(commands, (len(HEADINGS), 1)),
        np.repeat(HEADINGS, len(commands)),
        device,
    )
    report = {
        "initial_step": initial_step,
        "observation_history_frames": actor.history_length,
        "checkpoints_dir": str(checkpoints[0].parent),
        "stance": str(stance),
        "seed": 42,
        "headings_degrees": list(HEADINGS),
        "control_step_s": 0.02,
        "measured_seconds": 2.0,
        "trial_seconds": 5.0,
        "ranking_by": [
            "all_trials_fell_commands",
            "fell_trials",
            "median_relative_error",
            "continuation_steps",
        ],
        "commands": commands.tolist(),
        "results": [],
        "complete": False,
    }
    try:
        for checkpoint in checkpoints:
            metadata = json.loads((checkpoint / "metadata.json").read_text())
            if (
                metadata["initial_step"] != initial_step
                or metadata["velocity_coordinates"] != "heading_xy_world_yaw"
                or ("initialize_from" in metadata and Path(metadata["initialize_from"]).resolve() != initial.resolve())
            ):
                raise ValueError(f"保存点的初始轮数或速度坐标与评测不匹配 {checkpoint}")
            model = load_actor(checkpoint / "actor.pt")
            # The single-frame run trains only the velocity encoder. The ten-frame
            # run also updates the motion encoder and the shared decoder.
            if reference is not None:
                unchanged = [
                    k for k in reference
                    if not k.startswith(("encoders.velocity.", "goal_normalizers.velocity."))
                ]
                if not all(torch.equal(reference[k], model[k]) for k in unchanged):
                    raise ValueError(f"动作分支权重发生变化 {checkpoint}")
            actor.load_state_dict(model)
            start = monotonic()
            result = sim.step_test(actor, representation, commands)
            step = int(checkpoint.name.removeprefix("step-"))
            if step != metadata["continuation_steps"]:
                raise ValueError(f"保存点轮数记录与目录名不一致 {checkpoint}")
            result.update(
                continuation_steps=step,
                elapsed_seconds=monotonic() - start,
                actor=str(checkpoint / "actor.pt"),
            )
            if reference is not None:
                result["motion_tensors_equal"] = len(unchanged)
            report["results"].append(result)
            report["ranking"] = [
                x["continuation_steps"] for x in sorted(report["results"], key=rank_key)
            ]
            write_report(output, report)
            print(
                f"{step:6d} | 跌倒 {result['fell_trials']}/{result['total_trials']}"
                f" | 四次全倒 {result['all_trials_fell_commands']}"
                f" | 中位相对误差 {result['median_relative_error']}"
                f" | {result['elapsed_seconds']:.1f} 秒",
                flush=True,
            )
        report["complete"] = True
        write_report(output, report)
    finally:
        sim.env.close()


def stop_delay(mask):
    stable = np.convolve(mask, np.ones(50, dtype=int), mode="valid")
    valid = np.flatnonzero(stable == 50)
    return float((valid[0] + 50) * 0.02) if len(valid) else None


@torch.inference_mode()
def keyboard_test(sim, actor, representation, gears, headings):
    state = sim.reset()
    survived = torch.ones(len(gears), dtype=torch.bool, device=sim.goal.device)
    goal_speed = sim.goal.new_tensor(gears)
    feet = sim.raw.scene["evaluation_feet"]
    velocity, support = [], []
    for t in range(660):
        moving = 60 <= t < 210 or 360 <= t < 510
        sim.goal[:, 0] = goal_speed if moving else 0
        state = sim.advance(actor, representation, state, survived)
        velocity.append(sim.measured_velocity(state))
        support.append((feet.data.force[..., 2].abs() > 1).all(dim=1))
    measured = torch.stack(velocity).transpose(0, 1).cpu().numpy()
    supported = torch.stack(support).transpose(0, 1).cpu().numpy()
    cases = []
    for gear, heading, speed, both, alive in zip(
        gears, headings, measured, supported, survived.tolist(), strict=True
    ):
        horizontal = np.linalg.norm(speed[:, :2], axis=1)
        settled = both & (horizontal < 0.05) & (np.abs(speed[:, 2]) < 0.10)
        target = np.array([gear, 0.0])
        cases.append(
            {
                "command_m_s": float(gear),
                "heading_degrees": int(heading),
                "fell": not alive,
                "travel_error_m_s": (
                    [
                        float(
                            np.linalg.norm(
                                speed[end - 50 : end, :2].mean(axis=0) - target
                            )
                        )
                        for end in (210, 510)
                    ]
                    if gear and alive
                    else None
                ),
                "stop_delays_s": [
                    stop_delay(settled[start : start + 150]) if alive else None
                    for start in (210, 510)
                ],
                "last_second_speed_m_s": float(horizontal[-50:].mean())
                if alive
                else None,
            }
        )
    motion = [x for x in cases if x["command_m_s"] > 0]
    stationary = [x for x in cases if x["command_m_s"] == 0]
    motion_errors = [
        v for row in motion if row["travel_error_m_s"] for v in row["travel_error_m_s"]
    ]
    stopping = [v for row in motion for v in row["stop_delays_s"] if v is not None]
    return {
        "fell_trials": sum(x["fell"] for x in cases),
        "total_trials": len(cases),
        "successful_stops": len(stopping),
        "total_stops": 2 * len(motion),
        "successful_parked": sum(x["stop_delays_s"][1] is not None for x in stationary),
        "total_parked": len(stationary),
        "median_settle_time_s": float(np.median(stopping)) if stopping else None,
        "median_tracking_error_m_s": float(np.median(motion_errors))
        if motion_errors
        else None,
        "cases": cases,
    }


def evaluate_keyboard(checkpoints, initial, stance, output):
    from supermimic.scripts.train_utils import setup_device

    device = setup_device("cuda:0")
    torch.set_num_threads(1)
    actor, representation, initial_step = evaluation_actor(stance, initial, device)
    trial_goals = (0.0, 0.15, 0.30, 0.50, 0.75)
    gears = list(np.tile(trial_goals, len(HEADINGS)))
    headings = list(np.repeat(HEADINGS, len(trial_goals)).astype(int))
    sim = SpeedSimulation(
        stance, np.zeros((len(gears), 3)), headings, device, foot_contacts=True
    )
    report = {
        "initial_step": initial_step,
        "observation_history_frames": actor.history_length,
        "goals_m_s": list(trial_goals),
        "headings_degrees": list(HEADINGS),
        "phase_seconds": [1.2, 3.0, 3.0, 3.0, 3.0],
        "control_step_s": 0.02,
        "stop_confirmation_seconds": 1.0,
        "contacts_newtons_per_foot": 1.0,
        "results": [],
        "complete": False,
    }
    try:
        for checkpoint in sorted(checkpoints.glob("step-*")):
            step = int(checkpoint.name.removeprefix("step-"))
            actor.load_state_dict(load_actor(checkpoint / "actor.pt"))
            start = monotonic()
            result = keyboard_test(sim, actor, representation, gears, headings)
            result.update(continuation_steps=step, elapsed_seconds=monotonic() - start)
            report["results"].append(result)
            write_report(output, report)
            print(
                f"{step:6d} | 跌倒 {result['fell_trials']}/{result['total_trials']}"
                f" | 停稳 {result['successful_stops']}/{result['total_stops']}"
                f" | 误差 {result['median_tracking_error_m_s']} | {result['elapsed_seconds']:.1f} 秒",
                flush=True,
            )
        report["complete"] = True
        write_report(output, report)
    finally:
        sim.env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path)
    parser.add_argument("initial", type=Path)
    parser.add_argument("stance", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--keyboard", action="store_true")
    args = parser.parse_args()
    use_official_sources()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    runner = evaluate_keyboard if args.keyboard else evaluate
    runner(args.checkpoints, args.initial, args.stance, args.output)


if __name__ == "__main__":
    main()
