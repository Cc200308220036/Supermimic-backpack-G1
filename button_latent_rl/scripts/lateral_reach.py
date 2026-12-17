"""在同一面墙前比较原地按键及横移站稳后的按键，单位为米、秒和牛。"""

import argparse
import json
import math
from itertools import product
from pathlib import Path

import mujoco
import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator
import torch
import yaml

from env.button_env_cfg import CONFIGS
from env.latent_decoder_action import ROOT, joint_rows
from scripts.eval_sim2sim_grid import CONTROL_PERIOD_S, NativeTrial

WALK_MODEL = ROOT / "checkpoint_test/velocity-step-000250/policy_velocity.onnx"


def heading_axes(rotation):
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]), yaw


class LateralReach:
    def __init__(self, trial):
        self.trial = trial
        model = onnx.load(WALK_MODEL)
        meta = {item.key: item.value for item in model.metadata_props}
        names = [row["joint_name"] for row in joint_rows()]
        if (
            meta["joint_names"].split(",") != names
            or meta["velocity_coordinates"] != "heading_xy_world_yaw"
        ):
            raise ValueError("步行模型与按键模型的关节或坐标定义有差异")
        self.walk = ReferenceEvaluator(model)
        ranges = yaml.safe_load((CONFIGS / "train_curriculum.yaml").read_text())[
            "target_ranges"
        ]
        self.standing_band = ranges[-1][1]
        self.landing_band = ranges[0][1]

    def needs_move(self, y):
        return y < self.standing_band[0] or y > self.standing_band[1]

    def run(self, point, on_frame=None):
        t = self.trial
        point = np.asarray(point, dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError("键位需要三个有限坐标")
        if not self.needs_move(point[1]):
            return dict(t.run(point.tolist(), "force", on_frame), repositioned=False)

        d, face = t.start_scene(point)
        origin = d.qpos[:3].copy()
        feet0 = d.site_xpos[t.feet].copy()
        desired_y = point[1] - np.clip(point[1], *self.landing_band)
        landing = feet0.mean(0)[:2] + [0, desired_y]
        raw = np.zeros(29)
        history = None
        stable_ticks = 0
        peak_lift = np.zeros(2)
        peak_wall = 0.0
        move_end = "move_timeout"
        for tick in range(round(10.0 / CONTROL_PERIOD_S)):
            sensor, rotation = t.sensor(d)
            axes, yaw = heading_axes(rotation)
            error = landing - d.site_xpos[t.feet, :2].mean(0)
            near = np.linalg.norm(error) <= 0.045
            command = np.clip(2 * (axes[:2, :2] @ error), [-0.15, -0.20], [0.15, 0.20])
            command = np.r_[
                np.zeros(2) if near else command, np.clip(-2 * yaw, -0.4, 0.4)
            ]
            frame = np.r_[sensor, raw].astype(np.float32)
            if history is None:
                history = np.tile(frame, (10, 1))
            else:
                history[:-1] = history[1:]
                history[-1] = frame
            # 步行导出文件按观测字段依次排列各自的十帧历史。
            fields = np.split(history, [3, 6, 35, 64], axis=1)
            obs = np.concatenate([v.ravel() for v in fields] + [command]).astype(
                np.float32
            )
            raw = self.walk.run(["actions"], {"obs": obs[None]})[0][0]
            if not np.isfinite(raw).all():
                raise FloatingPointError("横移模型输出异常")
            d.ctrl[t.ctrl] = t.offset + t.scale * raw
            foot_load = np.full(2, np.inf)
            premature = ground = False
            for _ in range(t.substeps):
                mujoco.mj_step(t.model, d)
                loads = t.contacts(d)
                peak_wall = max(peak_wall, loads[1])
                premature |= loads[0] > 0.5
                ground |= loads[4] > 1
                foot_load = np.minimum(foot_load, loads[2:4])
            mujoco.mj_forward(t.model, d)
            feet = d.site_xpos[t.feet]
            peak_lift = np.maximum(peak_lift, feet[:, 2] - feet0[:, 2])
            error = np.linalg.norm(landing - feet[:, :2].mean(0))
            pelvis_up = t.sensor(d)[1][2, 2]
            up = min(d.xmat[t.torso, 8], pelvis_up)
            if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
                raise FloatingPointError("横移过程出现异常状态")
            stable = (
                near
                and error <= 0.045
                and np.min(foot_load) > 20
                and np.linalg.norm(d.qvel[:2]) < 0.08
                and pelvis_up > math.cos(math.radians(6))
                and np.linalg.norm(d.qvel[3:6]) < 0.30
            )
            stable_ticks = stable_ticks + 1 if stable else 0
            if on_frame is not None:
                drift = np.linalg.norm((feet - feet0).mean(0)[:2])
                on_frame(
                    d,
                    (tick + 1) * CONTROL_PERIOD_S,
                    "横移后站稳" if near else "横向换位",
                    None,
                    drift,
                    None,
                    None,
                    None,
                )
            if peak_wall > 1 or premature or ground:
                move_end = (
                    "wall"
                    if peak_wall > 1
                    else "early_cap"
                    if premature
                    else "body_ground"
                )
                break
            if d.qpos[2] < t.limits["fall_height_m"] or up < math.cos(math.radians(35)):
                move_end = "fall"
                break
            if stable_ticks >= 20:
                move_end = "ready"
                break

        move_s = (tick + 1) * CONTROL_PERIOD_S
        axes, _ = heading_axes(t.sensor(d)[1])
        target = axes @ (face - d.qpos[:3])
        info = dict(
            repositioned=True,
            x_m=point[0],
            y_m=point[1],
            z_m=point[2],
            mode="force",
            button_world_m=face.tolist(),
            move_end=move_end,
            move_s=move_s,
            requested_lateral_m=float(desired_y),
            pelvis_delta_m=(d.qpos[:3] - origin).tolist(),
            foot_delta_m=(feet - feet0).tolist(),
            peak_foot_lift_m=peak_lift.tolist(),
            stable_s=stable_ticks * CONTROL_PERIOD_S,
            approach_wall_n=float(peak_wall),
            target_at_handoff_m=target.tolist() if move_end == "ready" else None,
        )
        if move_end != "ready":
            return dict(
                info,
                end=move_end,
                end_s=move_s,
                end_stage="MOVE",
                success=False,
                physical_press=False,
                wall_hit=bool(peak_wall > 1),
                max_foot_mm=None,
            )

        def capture(data, time, stage, force, drift, truth, trigger, reason):
            on_frame(
                data,
                move_s + time,
                stage,
                force,
                drift,
                None if truth is None else move_s + truth,
                None if trigger is None else move_s + trigger,
                reason,
            )

        result = t.press(
            d, target.tolist(), face, axes, "force", capture if on_frame else None
        )
        result["press_episode_s"] = result["end_s"]
        for key in ("end_s", "physical_press_s", "trigger_s"):
            if result[key] is not None:
                result[key] += move_s
        return dict(result, **info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--target", nargs=3, type=float, action="append")
    args = parser.parse_args()
    torch.set_num_threads(1)
    trial = NativeTrial(args.weights, firm_stop=True)
    approach = LateralReach(trial)
    points = args.target or product(
        (0.38, 0.48),
        (-0.75, -0.65, -0.55, -0.45, 0.35, 0.45, 0.55, 0.65),
        (0.10, 0.44, 0.58),
    )
    records = []
    for point in points:
        fixed = trial.run(point, "force")
        mobile = approach.run(point)
        records.append(dict(point=list(point), standing=fixed, lateral=mobile))
        print(point, fixed["end"], mobile["end"], mobile["success"], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            dict(
                weights=str(args.weights.resolve()),
                walk=str(WALK_MODEL),
                control_period_s=CONTROL_PERIOD_S,
                stop_force_n=trial.cfg["stop_force_n"],
                records=records,
            ),
            allow_nan=False,
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
