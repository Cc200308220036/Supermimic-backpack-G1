"""订阅或回放反馈，计算影子关节目标。每个命令仅写入本地记录。"""

import argparse
import json
from pathlib import Path
import sys
import mujoco
import numpy as np
import torch
from deploy.vision_adapter import anchor_target
from env.latent_decoder_action import ROOT
from env.task_state import Stage, TaskState
from force_trigger.push_reaction import PushReaction, retract_reason
from force_trigger.torque_window import TorqueIntervals
from scripts.eval_sim2sim_grid import NativeTrial


def live_feedback(interface, seconds):
    # 使用现有只读订阅器的硬件报文及接收时间。
    sys.path.insert(0, str(ROOT / "G1_work"))
    from standing_handover_fixed.observe_robot import Observer, state_values

    observer = Observer(interface)
    readings, _ = observer.capture(seconds)
    for item in readings:
        m = item.message
        yield dict(
            received_ns=item.received_ns,
            source=item.handle,
            tick=m.tick,
            quaternion_wxyz=m.imu_state.quaternion,
            gyroscope_rad_s=m.imu_state.gyroscope,
            state=state_values(m),
            foot_force=getattr(m, "foot_force", None),
        )


def shadow(records, trial, target, seconds, stream):
    m = trial.model
    fk = PushReaction(m, trial.pos, trial.vel, trial.hand, trial.feet, trial.arm)
    win = TorqueIntervals()
    t = TaskState(1, "cpu")
    previous = start = None
    pending = []
    steps = 0
    for r in records:
        ns = r["received_ns"]
        if start is None:
            start = ns
        if ns - start >= seconds * 1e9:
            break
        state = np.asarray(r["state"], dtype=float)
        if (
            state.shape[0] != 29
            or state.shape[1] < 3
            or not np.isfinite(state[:, :3]).all()
        ):
            raise ValueError("需要完整的位置、速度和电机力矩反馈")
        quat = np.asarray(r["quaternion_wxyz"], dtype=float)
        gyro = np.asarray(r["gyroscope_rad_s"], dtype=float)
        if (
            not np.isfinite(np.r_[quat, gyro]).all()
            or abs(np.linalg.norm(quat) - 1) > 0.02
        ):
            raise ValueError("姿态或角速度反馈异常")
        # 回放文件可携带原来的高频采样包，现场输入逐条累积。
        if "samples" in r:
            pending.extend(r["samples"])
        else:
            pending.append((ns, r["source"], r["tick"], *state[trial.arm, 2]))
        if previous is not None and ns < previous:
            raise ValueError("反馈时间回退")
        if previous is not None and ns - previous < 20_000_000 and "samples" not in r:
            continue
        interval = win.read(ns, r["source"], pending)
        pending.clear()
        previous = ns
        rot = np.empty(9)
        mujoco.mju_quat2Mat(rot, quat)
        R = rot.reshape(3, 3)
        yaw = np.arctan2(R[1, 0], R[0, 0])
        c, s = np.cos(yaw), np.sin(yaw)
        local = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        sensor = np.r_[-R[2], gyro, state[:, 0] - trial.offset, state[:, 1]]
        if steps == 0:
            normal = local[0].copy()
        force = fk.estimate(state[:, 0], state[:, 1], quat, gyro, interval, normal)
        d = fk.data
        feet = d.site_xpos[trial.feet].mean(0)
        if steps == 0:
            face = d.qpos[:3] - feet + local.T @ target
            origin = d.qpos[:3] - feet
            anchor = local.copy()
            trial.normal = normal
            idle = trial.hand_front(d) - feet
            trial.policy.reset(
                sensor, R, local @ (trial.hand_front(d) - d.qpos[:3]), local @ normal
            )
        hand = trial.hand_front(d) - feet
        st = Stage(t.stage.item())
        goal = np.r_[
            target,
            local @ (face - (d.qpos[:3] - feet)),
            (local @ -normal)[:2],
            np.eye(4)[st],
            min(t.age.item() / 300, 1.0),
            st >= Stage.RETRACT,
            (0.085, 0, 0.10, 0)[st],
        ]
        geometry = trial.arm_geometry(d, origin + feet, anchor)
        command, ready = trial.policy.joint_targets(
            sensor, goal, R, t.stage, t.age, geometry
        )
        gap = float(normal @ face - fk.hand_front_x(normal))
        reason = retract_reason(st, (t.age.item() + 1) * 0.02, force, gap, trial.cfg)
        foot = r.get("foot_force")
        stable = (
            foot is not None
            and len(foot) == 2
            and min(foot) > 1
            and R[2, 2] > np.cos(np.deg2rad(6))
            and np.linalg.norm(d.qvel[:2]) < 0.08
        )

        def one(x):
            return torch.as_tensor([x])

        _, done = t.advance(
            one(np.linalg.norm(face - hand - 0.085 * normal)),
            one(gap),
            one(np.linalg.norm(hand - idle)),
            None,
            None,
            one(bool(stable)),
            one(0.0),
            force_return=one(reason is not None),
            trajectory_ready=ready,
        )
        out = dict(
            received_ns=ns,
            stage=st.name,
            gap_m=gap,
            force_n=force,
            return_reason=reason,
            sample_status=interval.status,
            shadow_target_rad=command.tolist(),
        )
        stream.write(json.dumps(out, allow_nan=False) + "\n")
        steps += 1
        if done.item():
            break
    if steps == 0:
        raise ValueError("没有收到有效反馈")
    return steps


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--trace", type=Path)
    src.add_argument("--interface")
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--target", nargs=3, type=float)
    target.add_argument("--vision-events", type=Path)
    p.add_argument("--seconds", type=float, default=12)
    args = p.parse_args()
    if args.seconds <= 0 or not np.isfinite(args.seconds):
        p.error("时长应为正数")
    xyz = (
        np.asarray(args.target)
        if args.target is not None
        else anchor_target(args.vision_events)
    )
    if not np.isfinite(xyz).all():
        p.error("目标坐标需要有限数值")
    torch.set_num_threads(1)
    trial = NativeTrial(args.checkpoint)
    with args.output.open("x") as stream:
        if args.trace:
            with args.trace.open() as trace:
                count = shadow(map(json.loads, trace), trial, xyz, args.seconds, stream)
        else:
            count = shadow(
                live_feedback(args.interface, args.seconds),
                trial,
                xyz,
                args.seconds,
                stream,
            )
    print(f"已记录 {count} 拍只读计算结果")
