"""用当前前进指令和双脚位置选择直行参考窗口，在原生 MuJoCo 对照走停表现。"""

import argparse
import json
import re
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.scene import Scene

from deploy.native_actor import NativeMotionController
from deploy.run_motion import Reference, rotation
from evaluation.walk_stop import DT, REFERENCE_SUITE, read_contacts, rollout, world_model
from training.fs2_capacity import read_checkpoint_metadata
from training.p4_config import ROOT, make_env_cfg, put_json


def heading(rot):
    return np.arctan2(rot[..., 1, 0], rot[..., 0, 0])


def yaw_matrix(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def feet_in_heading_frame(c, data):
    return (data.xpos[c.feet] - data.qpos[:3]) @ yaw_matrix(heading(rotation(data.qpos[3:7])))


class WalkingLibrary:
    def __init__(self, controller, manifest):
        self.refs, self.names = [], []
        indices, positions, velocities, feet, speeds = [], [], [], [], []
        scratch = mujoco.MjData(controller.model)
        # 同类动作的原始和镜像版本都保留，供左右脚接续。
        pattern = re.compile(r'walk_(forward_(loop|start|stop)_|ff_(loop|start|stop)_180_R_(very_)?slow_)')
        with manifest.open() as stream:
            for row in map(json.loads, stream):
                if not pattern.match(Path(row["clip_id"]).name):
                    continue
                if row["fps"] != round(1 / DT):
                    raise ValueError(f"参考帧率与控制频率不匹配 {row['clip_id']}")
                ref = Reference(ROOT, dict(row, file=row["path"]), controller.layout)
                horizon = int(ref.offsets[-1])
                frames = np.arange(0, len(ref.pose) - horizon, 5)
                if not len(frames):
                    continue
                # 前后两个半窗口分别计速，保留起步和刹停的速度变化。
                mid = horizon // 2
                local = []
                yaw = heading(ref.rotations[frames])
                for a, b in ((0, mid), (mid, horizon)):
                    delta = (ref.pose[frames+b, :2] - ref.pose[frames+a, :2]) / ((b-a)*DT)
                    local.append(np.stack((np.cos(yaw)*delta[:, 0] + np.sin(yaw)*delta[:, 1],
                                           -np.sin(yaw)*delta[:, 0] + np.cos(yaw)*delta[:, 1]), axis=-1))
                speed = np.stack(local, axis=1)
                turn = heading(ref.rotations[frames+horizon]) - yaw
                keep = (np.cos(turn) > np.cos(np.deg2rad(18))) & (np.abs(speed[..., 1]).max(1) < .25)
                frames = frames[keep]
                if not len(frames):
                    continue
                speeds.extend(speed[keep])
                for f in frames:
                    scratch.qpos[:7], scratch.qpos[controller.qpos] = ref.pose[f, :7], ref.pose[f, 7:]
                    mujoco.mj_kinematics(controller.model, scratch)
                    feet.append(feet_in_heading_frame(controller, scratch))
                indices.extend((len(self.refs), f) for f in frames)
                positions.extend(ref.joints[frames, :29])
                velocities.extend(ref.joints[frames, 29:])
                self.refs.append(ref)
                self.names.append(row["clip_id"])
        if not indices:
            raise ValueError("动作清单中缺少可用的直行窗口")
        self.index, self.pos, self.vel, self.feet, self.speeds = map(
            np.asarray, (indices, positions, velocities, feet, speeds))


class CommandWalk:
    def __init__(self, controller, library, stance):
        self.c, self.lib, self.stance = controller, library, stance
        self.clip, self.frame, self.t = -1, 0, 0
        self.events = []
        self.previous = 0.
        self.last_switch = 0
        self.braking = False
        self.heading_offset = 0.

    def __call__(self, data, history, command):
        return self.c.action(history, self.goal(data, command))

    def goal(self, data, command, yaw_offset=0.):
        vx, vy, yaw_rate = command
        if vx < 0 or vy != 0 or yaw_rate != 0 or not np.isfinite(vx):
            raise ValueError("此评测使用前进和归零指令")
        c, lib = self.c, self.lib
        base = rotation(data.qpos[3:7])
        if self.t == 0:
            self.forward = heading(base)
        base = yaw_matrix(-yaw_offset) @ base
        decelerating = vx < self.previous
        trigger = (vx == 0) != (self.previous == 0) or (decelerating and not self.braking)
        if vx == 0 and self.clip >= 0 and read_contacts(c, data)[0].min() > 1:
            # 双脚落地后，持续跟踪本次开局的站姿。
            self.clip = -1
        due = self.t % 20 == 0 and (vx > self.previous or self.t - self.last_switch >= 40)
        if (vx > 0 or self.clip >= 0) and (trigger or due):
            # 在控制帧中只读取当前指令和真实状态。窗口的速度来自离线参考动作。
            target = np.array([vx, 0.])
            score = np.mean(((lib.speeds-target) / .20)**2, axis=(1, 2))
            score += np.mean(((lib.pos-data.qpos[c.qpos]) / .55)**2, axis=1)
            score += np.mean(((lib.vel-data.qvel[c.qvel]) / 4.)**2, axis=1)
            foot_error = (lib.feet-feet_in_heading_frame(c, data)) / .12
            loads = read_contacts(c, data)[0]
            weights = 1 + loads / max(loads.sum(), 1.)
            score += np.mean(foot_error**2 * weights[None, :, None], axis=(1, 2))
            continuation = (lib.index[:, 0] == self.clip) & (lib.index[:, 1] == self.frame)
            score[continuation] -= .45
            if vx >= .05:
                # 两个半窗口都应在向前走，避免姿态接近的静止尾帧长期胜出。
                moving = (lib.speeds[:, :, 0] >= .5 * vx).all(axis=1)
                if moving.any():
                    score[~moving] = np.inf
            chosen = score.argmin()
            clip, frame = map(int, lib.index[chosen])
            if (clip, frame) != (self.clip, self.frame):
                self.heading_offset = self.forward - heading(lib.refs[clip].rotations[frame])
                self.last_switch = self.t
                self.events.append({"step": self.t, "clip": lib.names[clip], "frame": frame})
            self.clip, self.frame = clip, frame
        ref = self.stance if self.clip < 0 else lib.refs[self.clip]
        if self.clip < 0:
            # 起始站姿保持在实测第一帧，参考关节速度为零。
            goal = np.concatenate((np.tile(np.r_[ref.pose[0, 7:], np.zeros(29)], len(ref.offsets)),
                                   np.tile((base.T @ ref.rotations[0])[:, :2].ravel(), len(ref.offsets))))
        else:
            goal = ref.goal(self.frame, yaw_matrix(-self.heading_offset) @ base)
            self.frame = min(self.frame+1, len(ref.pose)-1)
        self.t += 1
        self.braking = decelerating
        self.previous = vx
        return goal


def evaluate(checkpoint, output):
    sys.path.insert(0, str(REFERENCE_SUITE))
    import record_native_comparison as suite
    from press_buttons import controller_config
    from evaluation.walk_stop_video import velocity_segment

    output.mkdir(parents=True, exist_ok=True)
    meta = read_checkpoint_metadata(checkpoint)
    clips = suite.select_clips()
    cfg = make_env_cfg(meta["config"], clips)
    model = Scene(cfg.scene, "cpu").compile()
    suite.nominal_physics(cfg, model)
    c = NativeMotionController.from_checkpoint(output, controller_config(meta, model, clips),
                                               model, checkpoint, meta["config"]["device"])
    wm = world_model(c, checkpoint, meta)
    manifest = (ROOT / meta["config"]["training_list"]).with_name("motions.jsonl")
    lib = WalkingLibrary(c, manifest)
    stance = Reference(ROOT, next(row for row in clips if row["video_id"] == "shift-one"), c.layout)
    report = {"checkpoint": str(checkpoint), "candidate_windows": len(lib.index), "tests": {}}
    for name, gear in (("slow", .15), ("medium", .30), ("fast", .50)):
        pair = {}
        for mode in ("velocity", "reference"):
            driver = CommandWalk(c, lib, stance) if mode == "reference" else None
            trace = output / f"{mode}-{name}.npz"
            result = rollout(c, stance, "original", gear, 1, wm, trace, reference_action=driver)
            with np.load(trace) as record:
                hold = record["phase"] == 2
                joints = record["state"][1:, 7:36][hold]
                sides = [c.layout["joint_names"].index(side+"_shoulder_pitch_joint") for side in ("left", "right")]
                result["shoulder_mean_deg"] = np.rad2deg(joints[:, sides].mean(0)).tolist() if len(joints) else None
            if driver:
                result["selected_windows"] = driver.events
            pair[mode] = result
        report["tests"][name] = pair
        put_json(output / "results.json", report)
    velocity_segment(suite, c, output / "reference-medium.npz", output / "reference-medium.mp4",
                     meta["completed_rounds"], "参考步态 · 原始站姿")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    evaluate(args.checkpoint.resolve(strict=True), args.output.resolve())
