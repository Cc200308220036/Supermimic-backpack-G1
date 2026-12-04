#!/usr/bin/env python3
"""从选定保存点启动一个阶段。--check 用小批量执行只读验证。"""

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DESIGN = ROOT / "training-design.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("arms", "wrist-heading", "velocity-only", "direction", "low025", "low020", "low015", "palm")
    )
    parser.add_argument("--parent", type=Path, help="经评测选中的保存点目录")
    parser.add_argument(
        "--standing-start", action="store_true", help="启用部署站姿起步采样"
    )
    parser.add_argument(
        "--check", action="store_true", help="32个环境检查；站姿组另核对完整起步并更新一次参数"
    )
    parser.add_argument(
        "--arm-control", action="store_true", help="首段对照实验，手臂辅助损失系数取零"
    )
    parser.add_argument("--balance-steady-sources", action="store_true",
                        help="0.25～0.40 米/秒恒速外部指令按来源选示范")
    parser.add_argument("--palm-weight", type=float, choices=(0.0, 0.05), default=0.0)
    args = parser.parse_args()
    cfg = json.loads(DESIGN.read_text())
    common, inputs = cfg["shared"], cfg["inputs"]
    palm = args.stage == "palm"
    velocity_only = args.stage == "velocity-only" or palm
    wrist_heading = velocity_only or args.stage == "wrist-heading"
    standing = args.standing_start or wrist_heading
    if args.stage != "arms" and not wrist_heading and args.parent is None and not args.check:
        parser.error("后续阶段请用 --parent 指定经评测选中的保存点")
    if args.arm_control and args.stage != "arms":
        parser.error("手臂对照实验使用 arms 阶段")
    parent = (args.parent or Path(cfg["initialize_from"])).resolve(strict=True)
    for name in (
        "actor.pt",
        "critic.pt",
        "velocity_critic.pt",
        "world_model.pt",
        "metadata.json",
    ):
        (parent / name).resolve(strict=True)
    stages = cfg["phases"]
    low = args.stage.startswith("low")
    phase = stages[2 if low else (1 if args.stage == "direction" else 0)]
    steps = phase["max_iterations"]
    if wrist_heading:
        steps = cfg["velocity_only" if velocity_only else "wrist_heading"]["max_iterations"]
    if palm:
        steps = cfg["palm"]["max_iterations"]
    low_speed = 0.0
    if low:
        low_speed = int(args.stage[3:]) / 100
        steps = next(
            x["iterations"] for x in phase["substages"] if x["vx"] == low_speed
        )
    name = (
        args.stage
        + ("-steady-sources" if args.balance_steady_sources else "")
        + ("-control" if args.arm_control else "")
        + ("-stance" if args.standing_start and not wrist_heading else "")
    )
    if palm:
        name = "palm-comparison/" + ("weight-005" if args.palm_weight else "weight-0")
    run_dir = ROOT / name
    # 各组在独立目录内生成现有格式的训练日志。
    if not args.check or standing:
        run_dir.mkdir(exist_ok=True)
        os.chdir(run_dir)
    values = {
        "initialize-from": parent,
        "robot-xml": cfg["robot_xml"],
        "motion-file": inputs["motion_file"],
        "velocity-reference-index": inputs["velocity_reference_index"],
        "device": common["device"],
        "num-envs": 32 if args.check else common["num_envs"],
        "env.seed": phase["seed"],
        "env.sim.mujoco.timestep": common["physics_dt"],
        "env.decimation": common["decimation"],
        "env.sim.mujoco.iterations": common["solver_iterations"],
        "env.sim.mujoco.ls-iterations": common["solver_ls_iterations"],
        "env.commands.motion.sampling-bin-seconds": common["sampling_bin_seconds"],
        "runner.sampling-mode": "return",
        "runner.actor-obs": common["actor_obs"],
        "runner.history-length": common["history_length"],
        "runner.velocity-history-backward-batch-size": common[
            "velocity_history_backward_batch_size"
        ],
        "runner.slot-mix.motion": 0.5,
        "runner.slot-mix.velocity": 0.5,
        "runner.latent-bc-weight": common["latent_bc_weight"],
        "runner.navigation-commands": True,
        "runner.mixed-navigation": True,
        "runner.external-motion-manifest": inputs["external_motion_manifest"],
        "runner.external-motion-holdout": inputs["existing_exclusions"],
        "runner.expanded-design": DESIGN,
        "runner.expanded-phase": "palm" if palm else ("wrist-heading" if wrist_heading else ("low" if low else args.stage)),
        "runner.arm-weight": 0 if args.arm_control else common["arm_aux"]["weight"],
        "runner.low-speed": low_speed,
        "runner.replay-ratio": common["replay_ratio"],
        "runner.max-iterations": steps,
        "runner.save-interval": common["save_interval"],
        "runner.run-name": "backpack-expanded-" + name.replace("/", "-"),
    }
    for key, settings in (("wm", common["world_model"]), ("policy", common["policy"])):
        values.update(
            {
                "runner." + key + "." + k.replace("_", "-"): v
                for k, v in settings.items()
            }
        )
    if velocity_only:
        values["runner.velocity-encoder-only"] = True
        values["navigation-schedule-steps"] = cfg["wrist_heading"]["max_iterations"]
    if palm:
        values["runner.palm-weight"] = args.palm_weight
    if args.balance_steady_sources:
        values["runner.balance-steady-sources"] = True
    if standing:
        values["runner.standing-pose"] = inputs["standing_pose"]
    if args.check:
        values.update(
            {
                "check-setup": True,
                "runner.buffer-size": 128 if standing else 16,
                "runner.policy.batch-size": 32,
            }
        )
    argv = [
        cfg["python"],
        "-u",
        "-m",
        "supermimic.scripts.train",
        "SuperMimic-GenCoord-G1",
    ]
    for key, value in values.items():
        argv.extend(("--" + key, str(value)))
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(cfg["pythonpath"]),
        MUJOCO_GL="egl",
        WANDB_MODE="offline",
        SUPERMIMIC_STAGE_SCRIPT=str(Path(__file__).resolve()),
    )
    if args.check:
        env["TORCH_COMPILE_DISABLE"] = "1"
    os.execve(cfg["python"], argv, env)


if __name__ == "__main__":
    main()
