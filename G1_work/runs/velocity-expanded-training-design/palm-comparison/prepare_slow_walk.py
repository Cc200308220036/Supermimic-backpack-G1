"""为背包 G1 生成 0.15～0.50 米/秒直行参考，并用原生仿真复核。"""

import argparse
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import mujoco
import numpy as np
import onnx
import torch
from onnx.reference import ReferenceEvaluator
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "evaluation"))

from arms import cfg, gait  # noqa: E402
from analyze_assets import heading  # noqa: E402
from data_tools.bones_seed import angular_velocity, unit_continuous  # noqa: E402
from mjlab.scripts.pack_motions import main as pack_motions  # noqa: E402
from mjlab.tasks.tracking.mdp.commands import MOTION_FIELDS, MotionLoader  # noqa: E402
from mjlab.utils.forward_kinematics import ForwardKinematics  # noqa: E402
from supermimic.representations import (  # noqa: E402
    GOAL_FRAME_STRIDE,
    NUM_GOAL_FRAMES,
    GenCoordRepresentation,
    _assemble_goal,
)
from supermimic.runners.run_config import load_runner_cfg  # noqa: E402
from supermimic.runners.supermimic_runner import build_actor  # noqa: E402
from supermimic.tasks.task_spec import build_actor_obs_td  # noqa: E402
from supermimic.tasks.velocity import VelocityReference  # noqa: E402

FPS = 50
DT = 1 / FPS
SIDES = ("left", "right")
GEARS = np.arange(15, 51, 5) / 100
SOURCE = ROOT / "evaluation/0.15米每秒摆臂参考/停步修正"
OLD = SOURCE / "修正后全身参考轨迹.npz"
START, CRUISE, BRAKE, STOP, END = 1, 2.5, 11, 12.5, 15.5


def frames(start, end):
    return slice(round(start * FPS), round(end * FPS))


def ramp(x):
    x = np.clip(x, 0, 1)
    return x**3 * (10 - 15 * x + 6 * x**2)


def forward_axis(quat):
    yaw = heading(quat)
    return np.stack((np.cos(yaw), np.sin(yaw)), axis=-1)


def tensor(array):
    return torch.as_tensor(array, dtype=torch.float32)


def reference(poses, names):
    pos, quat, joint = poses[:, :3], unit_continuous(poses[:, 3:7]), poses[:, 7:]
    return dict(
        fps=np.int32(FPS),
        joint_names=np.asarray(names),
        root_pos_w=pos.astype(np.float32),
        root_quat_w=quat.astype(np.float32),
        joint_pos=joint.astype(np.float32),
        root_lin_vel_w=np.gradient(pos, DT, axis=0).astype(np.float32),
        root_ang_vel_w=angular_velocity(quat, FPS).astype(np.float32),
        joint_vel=np.gradient(joint, DT, axis=0).astype(np.float32),
    )


def poses_of(ref):
    return np.column_stack(
        [ref[key] for key in ("root_pos_w", "root_quat_w", "joint_pos")]
    )


class Geometry:
    def __init__(self, names):
        self.model = mujoco.MjModel.from_xml_path(cfg["robot_xml"])
        m = self.model
        self.data = mujoco.MjData(m)
        joints = [m.joint(name).id for name in names]
        self.qpos = m.jnt_qposadr[joints]
        self.limits = m.jnt_range[joints]
        self.feet = [m.body(f"{side}_ankle_roll_link").id for side in SIDES]
        self.torso = m.body("torso_link").id
        self.leg = np.array(
            [
                [
                    names.index(f"{side}_{part}_joint")
                    for part in (
                        "hip_pitch",
                        "hip_roll",
                        "hip_yaw",
                        "knee",
                        "ankle_pitch",
                        "ankle_roll",
                    )
                ]
                for side in SIDES
            ]
        )
        self.leg_dofs = m.jnt_dofadr[np.array(joints)[self.leg]]
        self.arm = np.array(
            [
                [
                    i
                    for i, name in enumerate(names)
                    if name.startswith(side)
                    and any(part in name for part in ("shoulder", "elbow", "wrist"))
                ]
                for side in SIDES
            ]
        )
        self.hands = [self.mesh_geom(f"{side}_rubber_hand") for side in SIDES]
        self.hip_leg = [
            self.mesh_geom(f"{side}_{part}_link")
            for side in SIDES
            for part in (
                "hip_pitch",
                "hip_roll",
                "hip_yaw",
                "knee",
                "ankle_pitch",
                "ankle_roll",
            )
        ]
        self.soles = [
            [
                int(g)
                for g in np.flatnonzero(m.geom_bodyid == foot)
                if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE
            ]
            for foot in self.feet
        ]
        if not all(self.soles):
            raise ValueError("模型缺少足底碰撞体")

    def mesh_geom(self, name):
        m = self.model
        (geom,) = np.flatnonzero(
            (m.geom_type == mujoco.mjtGeom.mjGEOM_MESH)
            & (m.geom_dataid == m.mesh(name).id)
        )
        return int(geom)

    def place(self, pose):
        self.data.qpos[:7] = pose[:7]
        self.data.qpos[self.qpos] = pose[7:]
        mujoco.mj_fwdPosition(self.model, self.data)

    def reshape_stride(self, poses, along, scale, lift):
        """同步缩放骨盆和两脚的世界前进坐标，保留足底朝向与高度。"""
        foot_pos, foot_quat = [], []
        for pose in poses:
            self.place(pose)
            foot_pos.append(self.data.xpos[self.feet].copy())
            foot_quat.append(self.data.xquat[self.feet].copy())
        targets = np.asarray(foot_pos)
        origin = poses[0, :2].copy()
        # 固定缩放轴，使同一落脚点在整个支撑期始终映射到同一点。
        targets[..., :2] += (
            ((targets[..., :2] - origin) @ along)[..., None] * (scale - 1) * along
        )
        targets[..., 2] += lift
        poses[:, :2] += ((poses[:, :2] - origin) @ along)[:, None] * (scale - 1) * along
        return self.fit_ankles(poses, targets, np.asarray(foot_quat))

    def fit_ankles(self, poses, foot_positions, foot_quaternions, *, iterations=8):
        """在给定骨盆姿态下按左右踝目标求腿部关节角。"""
        m, d = self.model, self.data
        jac_pos, jac_rot = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        damping = 1e-5 * np.eye(6)
        errors = []
        for pose, foot_pos, foot_quat in zip(
            poses, foot_positions, foot_quaternions, strict=True
        ):
            self.place(pose)
            for side, body in enumerate(self.feet):
                indices = self.leg[side]
                dofs = self.leg_dofs[side]
                for _ in range(iterations):
                    delta = foot_pos[side] - d.xpos[body]
                    angle = np.zeros(3)
                    mujoco.mju_subQuat(angle, foot_quat[side], d.xquat[body])
                    angle = d.xmat[body].reshape(3, 3) @ angle
                    err = np.r_[delta, angle * 0.2]
                    if np.linalg.norm(err) < 0.00005:
                        break
                    mujoco.mj_jacBody(m, d, jac_pos, jac_rot, body)
                    jac = np.vstack((jac_pos[:, dofs], 0.2 * jac_rot[:, dofs]))
                    step = np.linalg.solve(jac.T @ jac + damping, jac.T @ err)
                    j = pose[7 + indices] + np.clip(step, -0.12, 0.12)
                    pose[7 + indices] = np.clip(j, *self.limits[indices].T)
                    self.place(pose)
                errors.append(float(np.linalg.norm(foot_pos[side] - d.xpos[body])))
        return max(errors)

    def inspect(self, poses, clear=False, *, check_upper_body=False):
        m, d = self.model, self.data
        targets = [self.hip_leg, self.hip_leg]
        if check_upper_body:
            upper_body = [self.mesh_geom(name) for name in ("pelvis", "torso_link", "backpack_base_link")]
            targets = [self.hip_leg + upper_body + [other] for other in reversed(self.hands)]
        feet, hands, sole, tilt, gaps = [], [], [], [], []
        for pose in poses:
            self.place(pose)
            feet.append(d.xpos[self.feet].copy())
            hands.append(
                (
                    (d.geom_xpos[self.hands] - d.xpos[self.torso])
                    @ d.xmat[self.torso].reshape(3, 3)
                )[:, 0]
            )
            sole.append(
                [
                    min(
                        d.geom_xpos[g, 2]
                        - m.geom_size[g, 0]
                        - m.geom_size[g, 1] * abs(d.geom_xmat[g, 8])
                        for g in group
                    )
                    for group in self.soles
                ]
            )
            tilt.append(np.degrees(np.arccos(np.clip(d.xmat[self.torso, 8], -1, 1))))
            if clear:
                gaps.append(
                    [
                        min(
                            mujoco.mj_geomDistance(m, d, hand, leg, 0.15, None)
                            for leg in parts
                        )
                        for hand, parts in zip(self.hands, targets, strict=True)
                    ]
                )
        return tuple(np.array(x) for x in (feet, hands, sole, tilt, gaps))

    def features(self, poses):
        feet, *_ = self.inspect(poses)
        lead = np.sum(
            (feet[:, 0, :2] - feet[:, 1, :2]) * forward_axis(poses[:, 3:7]), axis=1
        )
        position = gaussian_filter1d(lead, 1.8, mode="nearest")
        velocity = gaussian_filter1d(lead, 2, order=1, mode="nearest") * FPS
        return np.column_stack((np.ones(len(lead)), position, velocity))


class Simulation:
    def __init__(self, checkpoint):
        self.model, self.controller, self.feet = gait.scene()
        c = self.controller
        representation = GenCoordRepresentation(self.model.nu, tensor(c.offset))
        actor_dims = SimpleNamespace(
            representation=representation,
            num_actions=self.model.nu,
            num_goals=c.layout["env_goal_dim"],
        )
        metadata = json.loads((checkpoint / "metadata.json").read_text())
        setting = load_runner_cfg({"runner_cfg": metadata["runner"]})
        self.actor = build_actor(setting, actor_dims, "cpu").eval()
        self.actor.load_state_dict(
            torch.load(checkpoint / "actor.pt", map_location="cpu", weights_only=True)
        )
        self.actor.set_slot_mix({"motion": 1.0})
        self.velocity_actor = ReferenceEvaluator(
            onnx.load(str(checkpoint / "policy_velocity.onnx"))
        )
        self.names = list(c.layout["joint_names"])
        self.pose_order = np.r_[np.arange(7), c.qpos]
        self.ground = self.model.geom("terrain").id
        self.torso = self.model.body("robot/torso_link").id

    def run_speed(self, initial, command, *, correct_heading=False):
        session = self.velocity_actor
        if correct_heading:
            origin = initial.qpos[:2].copy()
            axis = forward_axis(initial.qpos[3:7])
            across = np.array([-axis[1], axis[0]])

            class HeadingSession:
                def run(self_, outputs, inputs):
                    obs = inputs["obs"].copy()
                    current = forward_axis(initial.qpos[3:7])
                    yaw = np.arctan2(current @ across, current @ axis)
                    lateral = (initial.qpos[:2] - origin) @ across
                    obs[0, -1] = np.clip(-1.3 * yaw, -0.20, 0.20)
                    obs[0, -2] = np.clip(-1.1 * lateral, -0.08, 0.08)
                    return self.velocity_actor.run(outputs, {"obs": obs})

            session = HeadingSession()
        return gait.run(
            self.model, self.controller, self.feet, initial, session, command
        )

    def seed(self, target, heading_deg):
        m, c = self.model, self.controller
        with np.load(cfg["inputs"]["standing_pose"]) as stance:
            d = gait.load_start(m, c, stance, 0, False)
        rz = Rotation.from_euler("z", heading_deg, degrees=True)
        d.qpos[:2] = 0
        d.qpos[3:7] = (rz * Rotation.from_quat(d.qpos[3:7], scalar_first=True)).as_quat(
            scalar_first=True
        )
        mujoco.mj_forward(m, d)
        t = np.arange(1, round(END * FPS) + 1) * DT
        weight = ramp((t - START) / (CRUISE - START)) * ramp(
            (STOP - t) / (STOP - BRAKE)
        )
        command = np.column_stack((target * weight, np.zeros((len(t), 2)))).astype(
            np.float32
        )
        record = self.run_speed(d, command, correct_heading=True)
        if record["fell"]:
            raise RuntimeError("速度底稿跌倒")
        return record["qpos"][:, self.pose_order], np.vstack(
            (record["force"][0], record["force"])
        )

    @torch.inference_mode()
    def track(self, ref):
        m, c = self.model, self.controller
        ref_pos = ref["root_pos_w"]
        ref_quat = ref["root_quat_w"]
        joint = np.column_stack((ref["joint_pos"], ref["joint_vel"]))
        d = gait.load_start(m, c, ref, 0, True)
        history = np.tile(
            c.sensor(d, gait.rotation(d.qpos[3:7]), np.zeros(m.nu)), (10, 1)
        )
        initial = d.qpos[self.pose_order].copy()
        actual, force, slip, twist = [initial], [], [], []
        n = len(joint)
        for i in range(n - 1):
            ix = np.minimum(i + np.arange(NUM_GOAL_FRAMES) * GOAL_FRAME_STRIDE, n - 1)
            _, goal = _assemble_goal(
                tensor(joint[ix].reshape(1, -1)),
                tensor(d.qpos[None, :3]),
                tensor(d.qpos[None, 3:7]),
                tensor(ref_pos[None, ix]),
                tensor(ref_quat[None, ix]),
            )
            action = self.actor(
                build_actor_obs_td({"motion": goal}, tensor(history[None]))
            ).numpy()[0]
            d.ctrl[c.ctrl] = c.offset + c.scale * action
            for _ in range(4):
                mujoco.mj_step(m, d)
                actual.append(d.qpos[self.pose_order].copy())
            mujoco.mj_forward(m, d)
            rot = gait.rotation(d.qpos[3:7])
            history[:-1] = history[1:]
            history[-1] = c.sensor(d, rot, action)
            forces, sliding = gait.contacts(m, d, c, self.feet, self.ground)
            force.append(forces)
            slip.append(sliding)
            along = forward_axis(d.qpos[3:7])
            twist.append(
                [along @ d.qvel[:2], np.linalg.norm(d.qvel[:2]), (rot @ d.qvel[3:6])[2]]
            )
            if (
                not np.isfinite(d.qpos).all()
                or d.qpos[2] < 0.48
                or d.xmat[self.torso, 8] < 0.7071
            ):
                break
        return dict(
            poses=np.array(actual),
            force=np.array(force),
            slip=np.array(slip),
            velocity=np.array(twist),
            completed=len(force) == n - 1,
        )


def build_candidate(seed, force, target, geo, coeff, stance, waist, variant):
    t = np.arange(len(seed)) * DT
    end = frames(CRUISE, BRAKE)
    native_forward = np.sum(
        np.gradient(seed[:, :2], DT, axis=0) * forward_axis(seed[:, 3:7]), axis=1
    )[end].mean()
    rate = min(1.0, np.sqrt(target / native_forward)) if variant == "short" else 1.0
    source_t = np.minimum(np.arange(round(t[-1] / (DT * rate)) + 1) * DT * rate, t[-1])
    poses = CubicSpline(t, seed)(source_t)
    poses[:, 3:7] = Slerp(t, Rotation.from_quat(seed[:, 3:7], scalar_first=True))(
        source_t
    ).as_quat(scalar_first=True)
    active = ramp((source_t - 0.55) / 1.4) * ramp((13.1 - source_t) / 1.5)
    features = geo.features(poses)
    for s in range(2):
        indices = 7 + geo.arm[s]
        walking = features @ coeff[s]
        walking[:, 0] = stance[indices[0]] + (walking[:, 0] - stance[indices[0]]) * 1.15
        poses[:, indices] = stance[indices] + active[:, None] * (
            walking - stance[indices]
        )
    # 停稳时沿用已做过实际跟踪核对的右肘姿态，并保持两肩外展。
    arm_move = ramp((source_t - 0.4) / 0.6)
    outward = [5.0, -8.0] if variant == "direct" else [8.0, -11.0]
    poses[:, 7 + geo.arm[:, 1]] += arm_move[:, None] * np.deg2rad(outward)
    right_elbow = 7 + geo.arm[1, 3]
    poses[:, right_elbow] -= np.deg2rad(6) * ramp((source_t - 11.8) / 0.65)
    along = forward_axis(poses[0, 3:7])
    scale = target / (rate * native_forward)
    clearance = np.zeros((len(source_t), 2))
    for side in range(2):
        height = (0.033, 0.050)[side] if target < 0.40 else 0.027
        lifted = force[:, side] < 5
        bounds = np.flatnonzero(np.diff(np.r_[False, lifted, False])).reshape(-1, 2)
        for start, end in bounds:
            if end - start < 5:
                continue
            phase = (source_t - (start - 2) * DT) / ((end - start + 4) * DT)
            clearance[:, side] += np.sin(np.pi * np.clip(phase, 0, 1)) ** 2 * height
    poses[:, waist] -= np.deg2rad(2) * active
    error = geo.reshape_stride(poses, along, scale, clearance)
    return (
        poses,
        source_t,
        dict(
            source_forward_m_s=float(native_forward),
            playback_rate=float(rate),
            stride_scale=float(scale),
            max_ankle_position_error_mm=1000 * error,
        ),
    )


def correlation(feet, hands, poses, where):
    along = forward_axis(poses[:, 3:7])
    rel = ((feet[:, :, :2] - poses[:, None, :2]) * along[:, None]).sum(-1)
    return [
        float(np.corrcoef(hands[where, s], rel[where, 1 - s])[0, 1]) for s in range(2)
    ]


def measure_path(poses, steady):
    axis = forward_axis(poses[0, 3:7])
    across = np.array([-axis[1], axis[0]])
    lateral = (poses[steady, :2] - poses[0, :2]) @ across
    yaw = np.degrees(np.unwrap(heading(poses[:, 3:7])))
    yaw = yaw[steady] - yaw[0]
    return dict(
        yaw_change_deg=float(yaw[-1] - yaw[0]),
        yaw_max_abs_deg=float(abs(yaw).max()),
        lateral_end_m=float(lateral[-1]),
        lateral_max_abs_m=float(abs(lateral).max()),
    )


def measure(geo, ref, trace, source_t, old=False, *, boundaries=None):
    poses = poses_of(ref)
    if boundaries is None:
        boundaries = (2.26, 12.38) if old else (CRUISE, BRAKE)
    cruise, brake = boundaries
    steady = (source_t >= cruise) & (source_t < brake)
    feet, hands, soles, tilt, gaps = geo.inspect(poses, True)
    along = forward_axis(poses[:, 3:7])
    mean_ref = np.sum(ref["root_lin_vel_w"][:, :2] * along, axis=1)[steady].mean()
    joint = ref["joint_pos"]
    limits = geo.limits
    result = dict(
        reference_m_s=float(mean_ref),
        reference_tilt_max_deg=float(tilt[steady].max()),
        reference_hand_gap_mm=(1000 * gaps.min(0)).tolist(),
        reference_sole_min_mm=(1000 * soles.min(0)).tolist(),
        reference_sole_height_p95_mm=(
            1000 * np.percentile(soles[steady], 95, axis=0)
        ).tolist(),
        reference_arm_opposite_correlation=correlation(feet, hands, poses, steady),
        reference_path=measure_path(poses, steady),
        within_joint_limits=bool(
            ((joint >= limits[:, 0] - 1e-5) & (joint <= limits[:, 1] + 1e-5)).all()
        ),
        completed=trace["completed"],
    )
    if not trace["completed"]:
        return result
    actual = trace["poses"][::4]
    feet, hands, soles, tilt, gaps = geo.inspect(trace["poses"], True)
    feet50, hands50, sole50, tilt50 = (
        values[::4] for values in (feet, hands, soles, tilt)
    )
    force = trace["force"]
    support = force > 10.0
    valid = steady[1:]
    landings = np.argwhere(support[1:] & ~support[:-1] & valid[1:, None])
    # 两个连续控制帧承重，略过同侧短暂离地后在原处着地。
    strikes = []
    last = [None, None]
    for step, side in landings:
        if step + 2 >= len(support) or not support[step + 2, side]:
            continue
        toe = feet50[step + 2, side, :2] @ along[0]
        if last[side] is None or toe - last[side] > 0.025:
            if not strikes or strikes[-1] != side:
                strikes.append(int(side))
            last[side] = toe
    idx = np.flatnonzero(steady)
    net = actual[idx[-1], :2] - actual[idx[0], :2]
    lateral = net @ np.array([-along[0, 1], along[0, 0]])
    yaw = np.unwrap(heading(actual[:, 3:7]))
    swing_height = [sole50[1:, side][valid & ~support[:, side]] for side in range(2)]
    result.update(
        tracked_m_s=float(trace["velocity"][valid, 0].mean()),
        tracked_ground_speed_at_stop_m_s=float(trace["velocity"][-50:, 1].mean()),
        tracked_path=measure_path(actual, steady),
        tracked_tilt_max_deg=float(tilt50[steady].max()),
        tracked_hand_gap_mm=(1000 * gaps.min(0)).tolist(),
        tracked_sole_min_mm=(1000 * soles.min(0)).tolist(),
        tracked_arm_opposite_correlation=correlation(feet50, hands50, actual, steady),
        tracked_height_min_m=float(actual[:, 2].min()),
        single_support_fraction=float((support[valid].sum(1) == 1).mean()),
        flight_fraction=float((support[valid].sum(1) == 0).mean()),
        foot_slip_m_s=float(trace["slip"][valid].mean()),
        cruise_duration_s=float((idx[-1] - idx[0]) * DT),
        sole_height_p95_mm=(1000 * np.percentile(sole50[steady], 95, axis=0)).tolist(),
        swing_height_p90_mm=[
            float(1000 * np.percentile(h, 90)) if len(h) else 0.0 for h in swing_height
        ],
        alternating_landings=[strikes.count(side) for side in range(2)],
        yaw_change_deg=float(np.degrees(yaw[idx[-1]] - yaw[idx[0]])),
        lateral_m=float(lateral),
        stop_double_support_fraction=float(support[-50:].all(1).mean()),
    )
    return result


def review(row, gear):
    tests = {
        "全段跟踪": row["completed"],
        "关节限位": row["within_joint_limits"],
        "参考速度": abs(row["reference_m_s"] - gear) <= 0.008,
    }
    if row["completed"]:
        tests.update(
            {
                "实际速度": abs(row["tracked_m_s"] - gear) <= max(0.025, 0.12 * gear),
                "左右交替着地": min(row["alternating_landings"]) >= 3,
                "支撑脚滑移": row["foot_slip_m_s"] <= 0.04,
                "双脚不腾空": row["flight_fraction"] <= 0.02,
                "躯干倾角": row["tracked_tilt_max_deg"] <= 23,
                "手与髋腿间距": min(
                    row["tracked_hand_gap_mm"] + row["reference_hand_gap_mm"]
                )
                > 0,
                "对侧摆臂": min(row["tracked_arm_opposite_correlation"]) > 0.45,
                "停稳": row["tracked_ground_speed_at_stop_m_s"] < 0.05
                and row["stop_double_support_fraction"] > 0.95,
                "直行": abs(row["yaw_change_deg"]) <= 5
                and abs(row["lateral_m"]) <= 0.03 * row["cruise_duration_s"],
                "参考足底": min(row["reference_sole_min_mm"]) >= -12,
                "摆动清地": min(row["swing_height_p90_mm"]) >= 8,
                "踝位复原": row["max_ankle_position_error_mm"] < 4,
            }
        )
    return [label for label, passed in tests.items() if not passed]


def write_json(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def write_candidate(output, row, ref, trace, t):
    for group, values in (("references", ref), ("tracking", trace)):
        folder = output / group
        folder.mkdir(exist_ok=True)
        np.savez_compressed(folder / f"{row['clip_id']}.npz", **values, source_time_s=t)


def finish_candidate(sim, geo, row, ref, trace, t):
    target = row["target_m_s"]
    metrics = row["metrics"]
    lo, hi = row["cruise_frames"]
    metrics["cruise_duration_s"] = (hi - lo) * DT
    reasons = review(metrics, target)
    if "手与髋腿间距" in reasons and metrics["tracked_hand_gap_mm"][1] <= 0:
        poses = poses_of(ref).astype(float)
        right_elbow = 7 + sim.names.index("right_elbow_joint")
        poses[:, right_elbow] -= np.deg2rad(10) * ramp((t - 11.8) / 0.65)
        revised = reference(poses, sim.names)
        replay = sim.track(revised)
        revised_metrics = metrics | measure(geo, revised, replay, t)
        revised_reasons = review(revised_metrics, target)
        if not revised_reasons:
            row["stop_elbow_extra_deg"] = -10
            row["metrics"] = revised_metrics
            ref, trace, reasons = revised, replay, revised_reasons
    row["failed_checks"] = reasons
    return ref, trace


def publish(batch, dataset):
    report = json.loads((batch / "metrics.json").read_text())
    accepted = [row for row in report["runs"] if not row["failed_checks"]]
    available = {row["target_m_s"] for row in accepted}
    if missing := set(GEARS) - available:
        raise ValueError(f"缺少合格速度档 {sorted(missing)}")
    if dataset.exists():
        raise FileExistsError(dataset)
    dataset.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dataset.parent) as directory:
        staging = Path(directory) / dataset.name
        pack_dataset(batch, staging, report, accepted)
        staging.rename(dataset)


def pack_dataset(batch, dataset, report, accepted):
    clips = dataset / "clips"
    tracking = dataset / "tracking"
    clips.mkdir(parents=True)
    tracking.mkdir()
    by_name = {}
    for row in accepted:
        key = row["clip_id"]
        name = f"{key}@0-{row['frames']}"
        by_name[name] = row
        shutil.copyfile(batch / "references" / f"{key}.npz", clips / f"{name}.npz")
        shutil.copyfile(batch / "tracking" / f"{key}.npz", tracking / f"{key}.npz")
    packed = dataset / "packed"
    pack_motions(str(clips / "*.npz"), str(packed))
    names = json.loads((packed / "joint_names.json").read_text())
    geo = Geometry(names)
    fk = ForwardKinematics(
        geo.model,
        torch.arange(1, geo.model.nbody),
        torch.as_tensor(geo.qpos),
        torch.tensor([foot - 1 for foot in geo.feet]),
    )
    loader = MotionLoader(str(packed), fk)
    ends = loader.motion_ends.tolist()
    rows, index = [], []
    base = 0
    for i, (name, end) in enumerate(zip(loader.motion_names, ends, strict=True)):
        row = by_name[name]
        lo, hi = row["cruise_frames"]
        manifest_row = dict(
            path=f"clips/{name}.npz",
            motion_index=i,
            packed_frames=[base, end],
            cruise_frames=[lo, hi + 1],
            target_forward_m_s=row["target_m_s"],
            source=row.get("source", "背包 G1 合成慢走"),
            variant=row["variant"],
            clip_id=row["clip_id"],
            source_frame_range=[0, end - base],
        )
        if "teacher_phases" in row:
            manifest_row["teacher_phases"] = row["teacher_phases"]
        rows.append(manifest_row)
        index.append(dict(index=i, start=0, end=end - base))
        with np.load(clips / f"{name}.npz") as expected:
            for field in MOTION_FIELDS:
                np.testing.assert_array_equal(
                    getattr(loader, field)[base:end].numpy(), expected[field]
                )
        base = end
    index_path = dataset / "velocity-reference.jsonl"
    index_path.write_text("".join(json.dumps(row) + "\n" for row in index))
    command = VelocityReference(loader, str(index_path), "cpu", per_frame_heading=True)
    ci = torch.arange(len(rows))
    mid = torch.tensor(
        [r["packed_frames"][0] + sum(r["cruise_frames"]) // 2 for r in rows]
    )
    if not torch.isfinite(command.command(ci, mid)).all():
        raise ValueError("速度指令含非有限值")
    if not all(torch.isfinite(values).all() for values in loader.body_state(mid)):
        raise ValueError("脚部位置或速度含非有限值")
    write_json(
        dataset / "selection.json",
        dict(
            fps=loader.fps,
            packed_clips=len(rows),
            packed_frames=ends[-1],
            duration_s=sum(row["duration_s"] for row in accepted),
            clips=rows,
        ),
    )
    write_json(dataset / "metrics.json", report)


def main(output, gears):
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=True)
    sim = Simulation(Path(cfg["initialize_from"]))
    names = sim.names
    geo = Geometry(names)
    with np.load(OLD) as raw:
        if list(raw["joint_names"]) != names:
            raise ValueError("参考轨迹关节顺序与模型不一致")
        old = {key: raw[key] for key in raw.files}
    old_poses = poses_of(old)
    steady = frames(2.7, 11.9)
    features = geo.features(old_poses)[steady]
    coeff = [
        np.linalg.lstsq(features, old_poses[steady, 7 + geo.arm[s]], rcond=None)[0]
        for s in range(2)
    ]
    waist = 7 + names.index("waist_pitch_joint")
    old_metrics = measure(
        geo, old, sim.track(old), np.arange(len(old_poses)) * DT, old=True
    )
    report = {
        "checkpoint": cfg["initialize_from"],
        "previous": str(OLD),
        "previous_metrics": old_metrics,
        "runs": [],
    }
    print("旧参考", old_metrics, flush=True)
    for target in gears:
        for label, nominal, degree in (
            ("direct", target, 0),
            ("short", max(0.23, target * 1.09), 90),
        ):
            seed, force = sim.seed(nominal, degree)
            poses, t, changes = build_candidate(
                seed, force, target, geo, coeff, old_poses[0], waist, label
            )
            ref = reference(poses, names)
            trace = sim.track(ref)
            metrics = measure(geo, ref, trace, t) | changes
            key = f"g1_walk_{round(target * 100):02d}_{label}"
            row = dict(
                clip_id=key,
                target_m_s=float(target),
                variant=label,
                seed_command_m_s=float(nominal),
                seed_heading_deg=degree,
                frames=len(poses),
                duration_s=float((len(poses) - 1) * DT),
                cruise_frames=np.flatnonzero((t >= CRUISE) & (t < BRAKE))[
                    [0, -1]
                ].tolist(),
                metrics=metrics,
            )
            ref, trace = finish_candidate(sim, geo, row, ref, trace, t)
            write_candidate(output, row, ref, trace, t)
            report["runs"].append(row)
            write_json(output / "metrics.json", report)
            print(
                key,
                "实际速度",
                row["metrics"].get("tracked_m_s"),
                "未满足项",
                row["failed_checks"],
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gears", nargs="+", type=float, default=GEARS)
    parser.add_argument("--publish", type=Path, metavar="DATASET")
    args = parser.parse_args()
    if args.publish:
        publish(args.output, args.publish)
    else:
        main(args.output, args.gears)
